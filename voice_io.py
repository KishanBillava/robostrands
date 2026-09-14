"""Opt-in, bounded microphone recording and local English speech recognition."""
import gc
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

DEFAULT_DEVICE = (
    "alsa_input.usb-Seeed_Studio_"
    "ReSpeaker_Lite_0000000001-00.analog-stereo"
)


class VoiceIO:
    def __init__(self, device=DEFAULT_DEVICE, seconds=5, speech=True):
        if not 3 <= seconds <= 20:
            raise ValueError("Recording duration must be between 3 and 20 seconds.")
        if not shutil.which("parecord"):
            raise RuntimeError("parecord is missing. Install the pulseaudio-utils package.")
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(
                "Voice recognition is missing. Run: python -m pip install -r requirements-voice.txt"
            ) from error

        self.device = device
        self.seconds = seconds
        self.speaker = (shutil.which("espeak-ng") or shutil.which("espeak")) if speech else None
        if speech and not self.speaker:
            print("Spoken replies unavailable. Install espeak-ng, or use --no-speech.")
        print("Loading base.en speech recognition on CPU. First use may download model files.")
        print("The microphone is OFF while the model loads.")
        self.model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)

    def speak(self, text):
        """Finish speaking before offering to record; text is never shell code."""
        if not self.speaker:
            return
        try:
            subprocess.run(
                [self.speaker, "--stdin"],
                input=str(text)[:2500],
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=90,
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Speech playback failed; use the printed reply. {error}")

    def say(self, text):
        print(text)
        self.speak(text)

    @staticmethod
    def _stop_recorder(process):
        if process.poll() is not None:
            return
        for stop_signal in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, stop_signal)
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=3)
                return
            except subprocess.TimeoutExpired:
                continue
        raise RuntimeError("Could not confirm microphone recorder shutdown.")

    def _record(self, target):
        # stderr goes to a temporary file to avoid pipe-buffer deadlocks.
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                [
                    "parecord", f"--device={self.device}", "--file-format=wav",
                    "--rate=16000", "--channels=2", "--format=s16le", str(target),
                ],
                stdout=subprocess.DEVNULL,
                stderr=errors,
                start_new_session=True,
            )
            ended_at_deadline = False
            try:
                try:
                    process.wait(timeout=self.seconds)
                except subprocess.TimeoutExpired:
                    ended_at_deadline = True
            finally:
                self._stop_recorder(process)

            errors.seek(0)
            details = errors.read(2000).decode(errors="replace").strip()
            # SIGINT can be reported either as a signal or as a normal exit.
            if not ended_at_deadline or process.returncode not in (0, -signal.SIGINT, 130):
                raise RuntimeError(f"Recording ended unexpectedly: {details or process.returncode}")
            if not target.is_file() or target.stat().st_size <= 44:
                raise RuntimeError("No usable audio was recorded. Check the microphone device.")

    def read_request(self):
        """Return confirmed text, empty text to retry, or None to cancel."""
        self.say("Press Enter when ready to record, or type q to exit.")
        if input("Record? [Enter/q]: ").strip():
            return None

        with tempfile.TemporaryDirectory(prefix="robot-voice-") as directory:
            target = Path(directory) / "request.wav"
            print(f"Recording for {self.seconds} seconds. Speak now...", flush=True)
            self._record(target)
            print("Microphone OFF. Transcribing locally...")
            segments, _ = self.model.transcribe(
                str(target), language="en", beam_size=5,
                vad_filter=True, condition_on_previous_text=False,
            )
            transcript = " ".join(segment.text.strip() for segment in segments).strip()
        # The temporary WAV is removed before transcript review or any agent call.
        if not transcript:
            self.say("No speech was recognized. No request was sent.")
            return ""
        print(f"\nHeard: {transcript}")
        if transcript.lower().strip(" .!?") in {"cancel", "stop", "exit", "quit", "do nothing"}:
            self.say("Cancelled. No robot task will run.")
            return None
        self.speak("Please check the transcript on screen. Type y to use it, or Enter to discard it.")
        if input("Use this transcript? [y/N]: ").strip().lower() != "y":
            print("Transcript discarded. No request was sent.")
            return ""
        return transcript

    def close(self):
        # Release CPU model resources before starting the robot policy.
        self.model = None
        gc.collect()
