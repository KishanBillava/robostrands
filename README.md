# RoboStrands: Voice-Guided Robot Skills

**Speak a trained robot task. Review it. Approve it. Watch it execute.**

**[Watch the RoboStrands demo on YouTube](https://www.youtube.com/watch?v=_6kJVML1XqQ)**

![RoboStrands workflow: speak, review the transcript, prepare the task, approve execution, and run the trained robot policy.](docs/images/robostrands-explainer.png)

*Illustrated overview; the actual application uses terminal prompts for transcript review and execution approval.*

RoboStrands uses the **Strands Agents SDK** to connect natural-language requests to a trained physical robot skill. An operator can speak through a ReSpeaker Lite microphone or type a request, review the prepared action, and approve a supervised pick-and-place rollout.

The project demonstrates an operator interface for **industrial and laboratory cobot workflows** using an SO101 tabletop arm. It is a working prototype, not a commercial cobot integration or a safety-certified collaborative application.

**Validated on September 13, 2026:** ReSpeaker input, local transcription, spoken replies, Strands tool selection, explicit keyboard approval, and a physical rollout. The operator confirmed that the cube reached the box and the robot returned home.

## The problem and who it helps

![RoboStrands pitch: simplify technical robot launches for lab technicians and small-workcell operators through a guided workflow with human approval.](docs/images/robostrands-pitch.png)

*Illustration of the problem, intended audience, and intended benefit; it does not depict a customer deployment.*

Laboratory technicians and small-workcell operators may need an already-configured pick-and-place operation on demand. Running that operation should not require remembering a long launch command or manually coordinating software environments.

This prototype separates two kinds of work:

- **The trained robot policy** performs the physical pick-and-place motion.
- **The Strands assistant** interprets a request and prepares the supported skill; the Python wrapper handles approval and launch coordination.

| Existing prototype workflow | With RoboStrands |
| --- | --- |
| Enter a long command containing robot, camera, and policy settings | Speak or type a request for the configured skill |
| Manually launch the policy in its environment | Approve a fixed launch into the LeRobot environment |
| Unload the local language model before robot inference | The wrapper requests Qwen unloading before launching LeRobot |
| Inspect logs to determine whether execution finished | Receive an explicit prompt to confirm the physical result |

The intended benefit is reduced routine launch work, not elimination of training, calibration, scene setup, supervision, or resetting the object between runs. No customer deployment, time-saving measurement, or reliability percentage is claimed.

### The cobot use case

The target interaction is: **an operator requests an existing robot skill in ordinary language instead of navigating a technical launch interface**.

Commercial robot routines can be taught and replayed; an operator does not necessarily command every waypoint on every cycle. The proposed assistant sits above those routines rather than replacing initial teaching or the robot controller. See the [Universal Robots training overview](https://academy.universal-robots.com/free-e-learning/e-series-e-learning/e-series-core-track/) for an example of teaching pick-and-place motions.

Here, the orange cube and box demonstrate that request-to-action pattern. Motion comes from a trained ACT policy, not from newly generated waypoints. Commercial cobot adapters, controller interlocks, and application-level safety validation remain future work.

## What works today

The only supported physical skill is:

> Pick up the orange cube, place it in the box, and return home.

- Typed input or on-demand ReSpeaker voice input.
- Local English speech recognition and local spoken replies.
- Transcript review before a spoken request reaches Strands.
- A Strands preparation tool that describes the fixed task without moving or simulating the robot.
- Dry-run mode that prevents robot execution.
- Exact keyboard approval, `RUN ROBOT`, before a live launch.
- A fixed 35-second LeRobot rollout followed by operator confirmation.
- No automatic retry after a physical rollout.

Requests for other objects, colors, destinations, or motions are unsupported. The model is instructed to explain limitations or ask for clarification. An unsupported blue-cube request was refused in the observed typed dry run; that observation is not a guarantee for every possible request.

### Why Strands?

Strands manages the conversation and connects model-selected tool calls to Python. The preparation tool records that it was actually called, so execution does not depend on the model merely saying “ready.”

With one skill, a button could also start the operation. The agent's current contribution is a conversational interface to that skill, including clarification and unsupported-request handling—not motion planning. Additional independently tested skills and operator studies would help establish its wider value.

The language model cannot edit the fixed rollout command, generate joint targets, or provide the keyboard approval through its response.

## Architecture

The diagram shows the implemented SO101 system. There is no commercial cobot controller in the current execution path.

```mermaid
flowchart TD
    U["Operator: typed request"] --> A["Strands Agent + Qwen via local Ollama"]
    M["ReSpeaker: on-demand recording"] --> W["base.en speech-to-text on CPU"]
    W --> K{"Operator accepts transcript?"}
    K -->|Yes| A
    K -->|No| J{"Voice attempts remaining?"}
    J -->|Yes| M
    J -->|No| X["Exit without robot motion"]
    A --> T["Fixed preparation tool: task description only"]
    A --> B["Printed reply and optional local speech"]
    B --> N{"Task actually prepared?"}
    T --> N
    N -->|No, voice mode| J
    N -->|No, typed mode| X
    N -->|Yes| D{"Dry-run enabled?"}
    D -->|Yes| X
    D -->|No| H{"Operator types RUN ROBOT?"}
    H -->|No| X
    H -->|Yes| Q["Unload Qwen; cancel on failure"]
    Q --> L["Fixed LeRobot launch in conda environment"]
    C["Camera and robot observations"] --> V["Trained ACT policy on GPU"]
    L --> V
    V --> R["SO101: 35-second rollout"]
    R --> E{"Process completed normally?"}
    E -->|No| F["Report error or interruption; inspect robot"]
    E -->|Yes| O["Operator confirms cube in box and return home"]
    O --> S["Print confirmed or unconfirmed outcome; no auto-retry"]
```

[Standalone Mermaid diagram](docs/architecture.mmd)

| Component | Responsibility |
| --- | --- |
| ReSpeaker Lite + `parecord` | Capture an operator-triggered recording |
| faster-whisper, `base.en` | Transcribe English locally on CPU using INT8 |
| eSpeak / eSpeak NG | Speak replies through the system's configured audio output |
| Strands + Ollama, `qwen3:4b-instruct` | Interpret requests, maintain short conversations, and select the preparation tool |
| Python wrapper | Review gates, dry-run enforcement, fixed launch, process handling, and outcome prompt |
| LeRobot + trained ACT policy | Use camera/robot observations to control the SO101 |
| Operator | Set up the scene, review, approve, supervise, and verify the result |

Speech recognition uses CPU rather than GPU. Its model is released after request preparation. Qwen uses `keep_alive="0"`, and the wrapper also runs `ollama stop` before launching ACT. It cancels the launch if that command fails; it does not independently measure free GPU memory.

## Project files

- [robot_agent.py](robot_agent.py): Strands agent, tool, approval gates, and fixed robot launch.
- [voice_io.py](voice_io.py): recording, transcription, transcript review, and speech output.
- [requirements.txt](requirements.txt): core Strands and Ollama Python dependencies.
- [requirements-voice.txt](requirements-voice.txt): optional speech-recognition dependency.
- [tests/test_voice_safety.py](tests/test_voice_safety.py): offline control-flow tests with fake hardware and models.
- [docs/architecture.mmd](docs/architecture.mmd): editable architecture source.
- [LICENSE](LICENSE): MIT license for the project's original code and documentation.

## Setup

### Reference configuration

This is the development configuration, not a minimum hardware specification:

| Item | Configuration |
| --- | --- |
| Operating environment | Linux; Python 3.10.12 |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB VRAM |
| System RAM | 32 GB |
| Ollama application | 0.34.0 |
| Agent packages | `strands-agents==1.55.1`, `ollama==0.6.2` |
| Speech packages installed at verification | `faster-whisper==1.2.1`, `ctranslate2==4.8.2` |
| Models | `qwen3:4b-instruct` and speech model `base.en` |
| Voice hardware | ReSpeaker Lite; operator-confirmed playback through an attached 4-ohm, 5-watt speaker |
| Robot | Calibrated SO101 follower with the trained orange-cube ACT policy |

The voice requirements file allows compatible versions rather than locking every dependency. The table records the versions installed on the development machine.

### 1. Set up the agent

Install and start Ollama using its [official Linux instructions](https://docs.ollama.com/linux), then download the local model:

```bash
ollama pull qwen3:4b-instruct
```

From the project directory, create a virtual environment if needed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If this project's environment already exists, activate it rather than creating it again.

Test task preparation without a robot launch:

```bash
python robot_agent.py --dry-run
```

At **Your request:** enter the supported orange-cube instruction. Typed mode accepts one request per program run. Run the program again for another request; do not enter natural-language instructions at the shell prompt.

The agent uses `http://127.0.0.1:11434`. This local execution path requires no AWS credentials or Bedrock access.

### 2. Set up voice input and spoken replies

Inside the same virtual environment:

```bash
python -m pip install -r requirements-voice.txt
```

On Ubuntu, install the recording and speech-output tools if needed:

```bash
sudo apt install pulseaudio-utils espeak-ng
```

The default microphone source is:

```text
alsa_input.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo
```

To inspect available input sources:

```bash
pactl list short sources
```

Use `--voice-device SOURCE_NAME` if your device name differs. Speech output follows the system's audio routing; the code does not explicitly select the ReSpeaker speaker output.

### 3. Run the tested voice dry run

```bash
python robot_agent.py --voice --dry-run --record-seconds 10
```

1. Wait for the speech-recognition model to load. First use may download model files; recording has not started yet.
2. Press Enter at `Record? [Enter/q]:`.
3. Wait for **Speak now**, then say: “Pick up the orange cube, place it in the box, and return home.”
4. Read the transcript. Type `y` to send it to Strands; any other response discards it.
5. Hear/read the reply. If the agent asks a question without preparing a task, record a follow-up when prompted.
6. Once the tool prepares the task, dry-run mode exits without launching the robot.

The **tested recording window is 10 seconds**. The code's default remains 5 seconds, with `--record-seconds` accepting 3–20 seconds. Initial five-second trials produced incomplete transcripts; the ten-second trial captured the full request.

**Current retry limit:** voice mode allows three recording attempts per run, including discarded and empty transcripts. A clarification can therefore arrive when no attempts remain. Restart the program if that happens. Separating recording retries from accepted conversation turns is a future improvement, not an implemented feature.

Use `--no-speech` for voice input with printed replies only. If eSpeak is unavailable, the application warns and continues without spoken output.

## Live robot operation

**Only use live mode with a calibrated robot, a tested standalone policy rollout, the trained starting arrangement, and a cleared, supervised workspace. Keep the appropriate hardware stop/power control accessible.**

### Required robot resources

The fixed launch currently uses these development-machine settings:

| Resource | Value |
| --- | --- |
| Conda executable | `/home/kishan/anaconda3/bin/conda` |
| Conda environment | `lerobot` |
| LeRobot working directory | `/home/kishan/lerobot/lerobot` |
| Rollout entry point | `lerobot-rollout` from the local LeRobot checkout |
| Policy checkpoint | `/home/kishan/lerobot/outputs/train/act_orange_cube_pick_place_v1/checkpoints/last/pretrained_model` |
| Robot configuration | `so101_follower`, ID `follower`, port `/dev/ttyACM0` |
| Camera | OpenCV camera 0, 640 × 480, 30 FPS, YUYV, V4L2, 3-second warmup |
| Policy device and duration | CUDA; 35-second rollout |

**Reproducibility limitation:** the custom LeRobot runtime, checkpoint, calibration, and scene setup are not bundled in this project folder. The physical demonstration currently depends on the author's configured machine. A generic LeRobot installation is not a verified substitute for this custom rollout entry point.

For another machine, provide those resources and review/adapt the fixed paths and settings in `robot_agent.py` before live operation. Robot settings are not currently exposed as command-line options.

### Execute an approved voice request

After a successful dry run and the physical checks above:

```bash
python robot_agent.py --voice --record-seconds 10
```

Accept a correct transcript, review the fixed task summary, then type `RUN ROBOT` only when ready. Any other input at that approval prompt cancels. For typed input instead, use `python robot_agent.py`.

After execution, answer `y` only if **both** the cube reached the box and the robot returned home. A normal process exit does not prove physical success. The result is printed to the terminal; there is no persistent outcome database or automatic retry.

The configured motion rollout is 35 seconds. Startup, model loading, and shutdown add time. “Return home” describes the trained task; the rollout logs additionally report a return to the initial captured position before disconnecting, so the starting arrangement matters.

### Safety boundaries

- The microphone is **off during robot motion**. Saying “stop” cannot interrupt the robot.
- Keyboard approval and model refusal are application controls, not safety-rated safeguards.
- Ctrl+C requests software shutdown. On interruption/timeout, the wrapper escalates process-group signals; forced termination does not guarantee a safe pose or return home.
- The 180-second subprocess timeout includes startup. It is not a hardware emergency stop or a motion-safety watchdog.
- There is no application-level collision checking, automatic visual success verification, or unattended operation.
- Model-generated “preview” means a task description only. No physics simulation occurs.
- Industrial use would require an appropriate controller integration and application risk assessment, including tooling, surroundings, and foreseeable misuse. See [manufacturer risk-assessment guidance](https://www.universal-robots.com/manuals/EN/HTML/SW5_19/Content/prod-usr-man/complianceUR3e/H_g5_sections/safety_g5/risk_assessment.htm).

## Validation and observed results

The physical evidence below comes from operator-shared terminal output and explicit operator confirmation, not independent visual inspection or an automated success detector.

| Test | Observed result |
| --- | --- |
| Standalone orange-cube policy | Operator reported successful pick-and-place and return |
| Earlier agent-to-robot integration | Completed rollout; operator confirmed success |
| Typed supported request, dry run | Preparation tool called; execution disabled |
| Typed blue-cube request, dry run | Refused without preparing a task |
| ReSpeaker input, 10-second dry run | Full instruction transcribed, accepted, and passed to the preparation tool |
| Spoken replies | Operator confirmed hearing output through the ReSpeaker-connected speaker |
| Voice → Strands → approval → real robot | Completed on September 13, 2026; operator confirmed cube in box and return home |
| Offline guard tests | 21 tests passed using fake models, recordings, and subprocesses |

### Voice-to-robot trial: September 13, 2026

Command used:

```bash
python robot_agent.py --voice --record-seconds 10
```

The transcript matched the requested task. The operator accepted it, Strands called the preparation tool, and the operator typed `RUN ROBOT`.

Reported log sequence:

- **16:48:20:** rollout context construction and policy loading began.
- **16:48:25:** robot/camera connected and the rollout loop started.
- **16:49:00:** the 35-second duration limit was reached.
- **16:49:03:** teardown completed after the reported return to the initial position.
- The operator answered `y` to the physical-success question.

The log contained one startup loop-rate warning at **3.5 Hz versus the 30 Hz target**. Earlier trials also included below-target rates. These observations need investigation and repeated measurement; successful trials alone do not establish production reliability or safe timing.

### Run the offline tests

```bash
python -m unittest discover -s tests -v
```

The tests cover dry-run enforcement, cancelled approval, rejected transcripts, voice clarification flow, bounded attempts, recording cleanup, and failure handling. They do not use the real microphone, download models, invoke a real robot, or measure recognition accuracy and physical safety.

## Privacy and resource use

Recording starts only after operator input and is time-limited. This implementation does not send recordings to a cloud speech API: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes locally, eSpeak synthesizes locally, and the selected Qwen model runs through local Ollama.

Initial software/model downloads require internet access. This is not a claim of system-wide network isolation, and Ollama's optional cloud features have not been explicitly disabled as part of this project.

Temporary WAV files are removed after transcription or handled errors. Transcripts remain in terminal output and the agent's in-memory conversation; abrupt termination may leave temporary files. Be mindful of nearby conversations when recording.

## Build provenance and acknowledgments

The author confirms that the orange-cube ACT policy was trained on **September 13, 2026**, during the hackathon submission period, and then connected to the agent. It is project work, not a policy trained before the hackathon. Training logs and checkpoint metadata should accompany its release.

The project's integration work includes the Strands preparation tool, fixed-command approval workflow, local voice interface, resource handoff, and outcome confirmation. AI assistance was used for implementation, testing, and documentation.

The project builds on existing Strands Agents SDK, LeRobot, Ollama, Qwen, faster-whisper/CTranslate2, eSpeak, and ReSpeaker/SO101 hardware. These upstream tools and base models are not original project inventions. The origin and revision of custom LeRobot modifications still need to be documented separately.

## Demo and submission status

**Intended track:** Professional Agents. **Positioning:** voice-assisted, human-approved access to trained robot skills for lab and workcell operators.

The live prototype and this README are ready to demonstrate; public packaging is not yet complete. The [official hackathon rules](https://agentsforhumans.devpost.com/rules) call for a public repository with necessary code/assets/instructions, an MIT or Apache license file, architecture documentation, a public working-demo video of at most five minutes, and an AWS Builder ID. AgentCore deployment is optional.

Completed:

- [x] Implement Strands tool-based task preparation.
- [x] Demonstrate typed dry runs, including an unsupported request.
- [x] Demonstrate speech input, transcript review, and spoken output.
- [x] Complete a voice-initiated physical rollout with human approval and confirmed outcome.
- [x] Document architecture, setup, observed results, and limitations.
- [x] Record the author's policy-training date and upstream acknowledgments.
- [x] Add an MIT license for the project's original code and documentation.
- [x] Add the author's [demo video link](https://www.youtube.com/watch?v=_6kJVML1XqQ).

Remaining before public submission:

- [ ] Provide the custom LeRobot source revision, environment setup, checkpoint access, and calibration/scene instructions.
- [ ] Review rights and preserve required notices for any third-party code and assets included in the release.
- [ ] Publish the repository after checking for secrets, private recordings, and unnecessary environment files.
- [ ] Verify that the linked demo is accessible to judges, is at most five minutes long, and shows the problem, audience, why it matters, spoken request, approval, robot motion, and physical result.
- [ ] Complete Devpost fields, supply the public links and AWS Builder ID, and document judging/testing access.

Demo video: [Watch RoboStrands on YouTube](https://www.youtube.com/watch?v=_6kJVML1XqQ). No public repository link has been added yet.

### License

RoboStrands' original code and documentation are licensed under the [MIT License](LICENSE). Third-party dependencies and model weights remain subject to their respective licenses; this license does not grant additional rights to those materials.

### Next development priorities

Separate discarded recordings from conversation-turn limits; measure transcription and rollout repeatability; package portable robot settings; validate the workflow with an intended operator; and only then consider adding more independently tested skills. These are future improvements, not current capabilities.
