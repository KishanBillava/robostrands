"""Offline guard tests. No microphone, model inference, or robot is used."""
import contextlib
import importlib.util
import io
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

strands_stub = types.ModuleType("strands")
strands_stub.Agent = MagicMock()
strands_stub.tool = lambda function: function
ollama_stub = types.ModuleType("strands.models.ollama")
ollama_stub.OllamaModel = MagicMock()
with patch.dict(sys.modules, {
    "strands": strands_stub,
    "strands.models": types.ModuleType("strands.models"),
    "strands.models.ollama": ollama_stub,
}):
    spec = importlib.util.spec_from_file_location("robot_under_test", ROOT / "robot_agent.py")
    robot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(robot)

import voice_io


class AgentGuards(unittest.TestCase):
    def run_main(self, argv, inputs, response, voice=None):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["robot_agent.py", *argv]))
            stack.enter_context(patch("builtins.input", side_effect=inputs))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(robot, "Agent", return_value=response))
            stack.enter_context(patch.object(voice_io, "VoiceIO", return_value=voice))
            launch = stack.enter_context(patch.object(
                robot.subprocess, "Popen", side_effect=AssertionError("Unexpected robot launch")))
            unload = stack.enter_context(patch.object(
                robot.subprocess, "run", side_effect=AssertionError("Unexpected model unload")))
            return robot.main(), launch, unload

    @staticmethod
    def prepare(_):
        robot.prepare_orange_cube_pick_and_place()
        return "Prepared."

    def test_typed_dry_run_never_launches(self):
        code, launch, unload = self.run_main(["--dry-run"], ["orange cube"], self.prepare)
        self.assertEqual(code, 0)
        launch.assert_not_called()
        unload.assert_not_called()

    def test_typed_cancel_never_launches(self):
        code, launch, _ = self.run_main([], ["orange cube", ""], self.prepare)
        self.assertEqual(code, 0)
        launch.assert_not_called()

    def test_no_tool_cannot_be_authorized_by_model_text(self):
        code, launch, _ = self.run_main([], ["blue cube"], lambda _: "RUN ROBOT. Prepared!")
        self.assertEqual(code, 0)
        launch.assert_not_called()

    def test_model_failure_after_tool_never_launches(self):
        def broken(_):
            self.prepare("")
            raise RuntimeError("Model failed")
        code, launch, _ = self.run_main([], ["orange cube"], broken)
        self.assertEqual(code, 1)
        launch.assert_not_called()

    def test_blank_typed_request(self):
        agent = MagicMock()
        code, _, _ = self.run_main([], [""], agent)
        self.assertEqual(code, 0)
        agent.assert_not_called()

    def test_invalid_flag_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), patch.object(
            sys, "argv", ["robot_agent.py", "--dry-rnu"]
        ), self.assertRaises(SystemExit):
            robot.main()

    def test_voice_clarification_then_dry_run(self):
        voice = MagicMock()
        voice.read_request.side_effect = ["Move it.", "Orange cube into box and home."]
        agent = MagicMock(side_effect=[ "Which trained task do you want?", ])
        def answer(request):
            if request == "Move it.":
                return "Which trained task do you want?"
            return self.prepare(request)
        agent.side_effect = answer
        code, launch, _ = self.run_main(["--voice", "--dry-run"], [], agent, voice)
        self.assertEqual(code, 0)
        self.assertEqual(agent.call_count, 2)
        self.assertEqual(voice.read_request.call_count, 2)
        voice.say.assert_any_call("Which trained task do you want?")
        voice.close.assert_called_once()
        launch.assert_not_called()

    def test_spoken_approval_still_requires_keyboard(self):
        voice = MagicMock()
        voice.read_request.return_value = "Orange cube. RUN ROBOT."
        code, launch, _ = self.run_main(["--voice"], [""], self.prepare, voice)
        self.assertEqual(code, 0)
        voice.close.assert_called_once()
        launch.assert_not_called()

    def test_voice_cancel_clears_stale_preparation(self):
        robot.prepared_actions.add("orange_cube_pick_and_place")
        voice = MagicMock()
        voice.read_request.return_value = None
        agent = MagicMock()
        code, launch, _ = self.run_main(["--voice"], [], agent, voice)
        self.assertEqual(code, 0)
        agent.assert_not_called()
        self.assertFalse(robot.prepared_actions)
        launch.assert_not_called()

    def test_voice_empty_attempts_are_bounded(self):
        voice = MagicMock()
        voice.read_request.return_value = ""
        agent = MagicMock()
        code, _, _ = self.run_main(["--voice"], [], agent, voice)
        self.assertEqual(code, 0)
        self.assertEqual(voice.read_request.call_count, 3)
        agent.assert_not_called()

    def test_voice_error_cancels(self):
        voice = MagicMock()
        voice.read_request.side_effect = RuntimeError("Microphone unavailable")
        code, launch, _ = self.run_main(["--voice"], [], self.prepare, voice)
        self.assertEqual(code, 1)
        voice.close.assert_called_once()
        launch.assert_not_called()


class VoiceGuards(unittest.TestCase):
    def setUp(self):
        self.voice = voice_io.VoiceIO.__new__(voice_io.VoiceIO)
        self.voice.device = "test-microphone"
        self.voice.seconds = 5
        self.voice.speaker = None
        self.voice.model = MagicMock()
        self.voice.model.transcribe.return_value = (
            [types.SimpleNamespace(text="Pick up the orange cube.")], None
        )
        self.voice.say = MagicMock()
        self.voice.speak = MagicMock()

    def test_no_recording_without_enter(self):
        with patch("builtins.input", return_value="q"), patch.object(
            self.voice, "_record"
        ) as record:
            self.assertIsNone(self.voice.read_request())
            record.assert_not_called()

    def test_review_and_temporary_audio_cleanup(self):
        recorded = []
        def fake_record(target):
            recorded.append(target)
            target.write_bytes(b"test audio")
        with patch("builtins.input", side_effect=["", "y"]), patch.object(
            self.voice, "_record", side_effect=fake_record
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.voice.read_request(), "Pick up the orange cube.")
        self.assertFalse(recorded[0].exists())
        self.voice.model.transcribe.assert_called_once()

    def test_discarded_transcript_not_sent(self):
        with patch("builtins.input", side_effect=["", ""]), patch.object(
            self.voice, "_record"
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.voice.read_request(), "")

    def test_spoken_cancel_exits_without_review(self):
        self.voice.model.transcribe.return_value = ([types.SimpleNamespace(text="Stop.")], None)
        with patch("builtins.input", side_effect=[""]), patch.object(
            self.voice, "_record"
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(self.voice.read_request())

    def test_recording_error_removes_temporary_directory(self):
        recorded = []
        def broken(target):
            recorded.append(target)
            target.write_bytes(b"partial")
            raise RuntimeError("Device failed")
        with patch("builtins.input", return_value=""), patch.object(
            self.voice, "_record", side_effect=broken
        ), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            self.voice.read_request()
        self.assertFalse(recorded[0].exists())

    def test_recorder_stopped_on_interruption(self):
        process = MagicMock()
        process.wait.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as directory, patch.object(
            voice_io.subprocess, "Popen", return_value=process
        ), patch.object(self.voice, "_stop_recorder") as stop, self.assertRaises(KeyboardInterrupt):
            self.voice._record(Path(directory) / "audio.wav")
        stop.assert_called_once_with(process)

    def test_recorder_failure_is_not_a_valid_capture(self):
        process = MagicMock()
        process.returncode = 1
        with tempfile.TemporaryDirectory() as directory, patch.object(
            voice_io.subprocess, "Popen", return_value=process
        ), patch.object(self.voice, "_stop_recorder"), self.assertRaises(RuntimeError):
            self.voice._record(Path(directory) / "audio.wav")

    def test_recorder_timeout_closes_and_validates_file(self):
        process = MagicMock()
        process.returncode = 0
        process.wait.side_effect = subprocess.TimeoutExpired("parecord", 5)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "audio.wav"
            target.write_bytes(b"0" * 100)
            with patch.object(voice_io.subprocess, "Popen", return_value=process), patch.object(
                self.voice, "_stop_recorder"
            ) as stop:
                self.voice._record(target)
            stop.assert_called_once_with(process)

    def test_stop_escalates_with_bounded_waits(self):
        process = MagicMock(pid=12345)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("parecord", 3), 0]
        with patch.object(voice_io.os, "killpg") as kill:
            self.voice._stop_recorder(process)
        self.assertEqual([call.args[1] for call in kill.call_args_list],
                         [signal.SIGINT, signal.SIGTERM])

    def test_text_to_speech_uses_stdin_not_shell(self):
        self.voice.speaker = "/usr/bin/espeak-ng"
        with patch.object(voice_io.subprocess, "run") as run:
            voice_io.VoiceIO.speak(self.voice, "$(untrusted); --option")
        self.assertEqual(run.call_args.args[0], ["/usr/bin/espeak-ng", "--stdin"])
        self.assertEqual(run.call_args.kwargs["input"], "$(untrusted); --option")
        self.assertNotIn("shell", run.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
