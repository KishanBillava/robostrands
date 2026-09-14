import argparse
import os
import signal
import subprocess
import sys

from strands import Agent, tool
from strands.models.ollama import OllamaModel


MODEL_ID = "qwen3:4b-instruct"
prepared_actions = set()


@tool
def prepare_orange_cube_pick_and_place() -> dict:
    """Prepare the robot's trained orange-cube pick-and-place task.

    Use when asked to pick up the orange cube, put it in the box,
    and return home. This tool only previews the action.
    It creates a task description; it does not simulate or move the robot.
    """
    print("\n[TOOL CALLED: Preparing orange-cube pick-and-place]")

    prepared_actions.add("orange_cube_pick_and_place")

    return {
        "status": "preview_only",
        "task": (
            "Pick up the orange cube, place it in the box, "
            "and return to the home position"
        ),
        "robot": "SO101 follower",
        "policy": "act_orange_cube_pick_place_v1",
        "rollout_duration_seconds": 35,
        "robot_moved": False,
        "simulation_run": False,
        "next_step": "Human approval is required before execution.",
    }


def stop_rollout(process):
    """Request shutdown of the rollout and its process group."""
    for stop_signal, wait_seconds in [
        (signal.SIGINT, 10),
        (signal.SIGTERM, 5),
        (signal.SIGKILL, 5),
    ]:
        try:
            os.killpg(process.pid, stop_signal)
        except ProcessLookupError:
            return

        try:
            process.wait(timeout=wait_seconds)
            return
        except subprocess.TimeoutExpired:
            continue

    print("Could not confirm process shutdown. Check the robot directly.")


def prepare_request(agent, voice=None):
    """Keep the typed flow unchanged; allow up to three reviewed voice turns."""
    for _ in range(3 if voice else 1):
        prepared_actions.clear()
        user_request = voice.read_request() if voice else input("\nYour request: ").strip()
        if user_request is None or (not voice and not user_request):
            print("No request entered. Exiting.")
            return False
        if not user_request:
            continue

        print("\nProcessing your request...")
        result = agent(user_request)
        if voice:
            voice.say(str(result))
        else:
            print(result)

        # A tool call is the only preparation signal; prose cannot authorize it.
        if "orange_cube_pick_and_place" in prepared_actions:
            return True
        if voice:
            print("No task prepared. You may record a clarification or another request.")
    print("No robot task was prepared. Exiting.")
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the trained orange-cube robot task with Strands."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the task only; never launch the robot rollout.",
    )
    parser.add_argument("--voice", action="store_true", help="Use reviewed microphone input.")
    parser.add_argument("--no-speech", action="store_true", help="Print replies without speaking them.")
    parser.add_argument("--voice-device", help="PulseAudio source name; defaults to ReSpeaker Lite.")
    parser.add_argument("--record-seconds", type=int, choices=range(3, 21), default=5)
    args = parser.parse_args()
    prepared_actions.clear()

    model = OllamaModel(
        host="http://127.0.0.1:11434",
        model_id=MODEL_ID,
        options={"num_ctx": 2048},
        max_tokens=512,
        keep_alive="0",
    )

    agent = Agent(
        model=model,
        tools=[prepare_orange_cube_pick_and_place],
        system_prompt=(
            "You help a person use a robot with exactly one trained skill: "
            "pick up the orange cube, place it in the box, and return home. "
            "Call prepare_orange_cube_pick_and_place only when the user "
            "requests that supported action or a preview of it. "
            "Do not substitute the orange-cube skill for another task. "
            "Requests involving other objects, colors, destinations, "
            "or movements are unsupported. Explain that briefly without "
            "calling the tool. "
            "For vague requests, ask for clarification without calling "
            "the tool. For questions about capabilities, answer without "
            "calling the tool. Respect requests to cancel or do nothing. "
            "After a tool call, describe the result in two sentences. "
            "Preparation creates a task description only: no simulation "
            "and no robot motion have occurred. Never claim otherwise. "
            "A separate Python confirmation step controls execution."
        ),
        callback_handler=None,
    )

    print("\nRobot assistant")
    print("Available skill: orange cube -> box -> home")
    print("Up to three voice turns per run." if args.voice else
          "One request per run. Press Enter without a request to exit.")
    if args.dry_run:
        print("DRY RUN: Robot execution is disabled.")

    voice = None
    try:
        if args.voice:
            from voice_io import DEFAULT_DEVICE, VoiceIO
            voice = VoiceIO(
                device=args.voice_device or DEFAULT_DEVICE,
                seconds=args.record_seconds, speech=not args.no_speech,
            )
        if not prepare_request(agent, voice):
            return 0
    except Exception as error:
        print(f"\nRequest processing failed: {error}")
        print("No robot rollout started.")
        return 1
    finally:
        if voice:
            voice.close()

    # Enforced in Python, regardless of what the model says or requests.
    if args.dry_run:
        print("\nDRY RUN: Task prepared; robot execution is disabled.")
        if voice:
            voice.speak("Dry run complete. The task is prepared, but robot execution is disabled.")
        return 0

    # Fixed command: the model cannot change these arguments.
    command = [
        "/home/kishan/anaconda3/bin/conda",
        "run",
        "--no-capture-output",
        "-n",
        "lerobot",
        "lerobot-rollout",
        "--strategy.type=base",
        (
            "--policy.path=/home/kishan/lerobot/outputs/train/"
            "act_orange_cube_pick_place_v1/checkpoints/last/pretrained_model"
        ),
        "--robot.type=so101_follower",
        "--robot.port=/dev/ttyACM0",
        "--robot.id=follower",
        (
            "--robot.cameras={front: {type: opencv, index_or_path: 0, "
            "width: 640, height: 480, fps: 30, fourcc: 'YUYV', "
            "backend: V4L2, warmup_s: 3}}"
        ),
        (
            "--task=Pick up the orange cube, place it in the box, "
            "and return to the home position"
        ),
        "--device=cuda",
        "--duration=35",
        "--display_data=false",
    ]

    print("\nReady: SO101 orange-cube pick-and-place.")
    print("The trained policy will run for a 35-second rollout.")
    print("Use your tested starting arrangement and keep the area clear.")

    if voice:
        voice.speak(
            "Prepared action: orange cube into the box, then return home. "
            "Keep the area clear. Review the task on screen. "
            "Type RUN ROBOT on the keyboard to execute, or Enter to cancel."
        )

    confirmation = input(
        "Type RUN ROBOT to execute, or press Enter to cancel: "
    ).strip()

    if confirmation != "RUN ROBOT":
        print("Cancelled. No rollout started.")
        return 0

    # Release Qwen's GPU memory before loading the ACT policy.
    print("\nUnloading Qwen before starting LeRobot...")

    try:
        subprocess.run(
            ["ollama", "stop", MODEL_ID],
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Could not unload Qwen: {error}")
        print("Robot rollout cancelled.")
        return 1

    print("\nStarting LeRobot. Its logs will appear below.")

    try:
        process = subprocess.Popen(
            command,
            cwd="/home/kishan/lerobot/lerobot",
            start_new_session=True,
        )
    except OSError as error:
        print(f"Could not launch LeRobot: {error}")
        return 1

    try:
        # Includes startup and model loading.
        # The robot's configured rollout duration remains 35 seconds.
        return_code = process.wait(timeout=180)

    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        print("\nStopping rollout processes...")
        stop_rollout(process)
        print("Rollout interrupted. Check the robot's position.")
        return 1

    if return_code != 0:
        print(f"LeRobot exited with an error (code {return_code}).")
        print("Task success has not been confirmed.")
        return 1

    print("\nRollout process finished.")
    print("Physical task success still requires your confirmation.")

    if voice:
        voice.speak(
            "The rollout process finished. Did the cube reach the box and the robot return home? "
            "Confirm using the keyboard."
        )
    outcome = input(
        "Did the cube reach the box AND the robot return home? [y/N]: "
    ).strip().lower()

    if outcome == "y":
        print("Outcome: success confirmed by you.")
    else:
        print("Outcome: not confirmed. No automatic retry.")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(1)
