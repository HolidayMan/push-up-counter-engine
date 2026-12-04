# Push-up Counter Engine

Count completed push-ups in a video file, including a downloaded Telegram video note. The engine returns the rep count, the time of each completed ascent in seconds, the exercise variant, and the votes behind the result.

## Installation

Use Python 3.12 on macOS or Linux. Both `ffmpeg` and `ffprobe` must be on your `PATH`.

```sh
git clone https://github.com/HolidayMan/push-up-counter-engine.git
cd push-up-counter-engine
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
mkdir -p .models
curl -fL 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -o .models/pose_landmarker_lite.task
export PUSHUP_POSE_MODEL="$PWD/.models/pose_landmarker_lite.task"
```

Set `PUSHUP_POSE_MODEL` in the environment where the bot runs. The SHA-256 checksum of the model file is `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`.

## Using the engine from a bot

Download the video and pass its local path to `count_video`. Use the result's `status` to decide whether to add reps to a participant's score.

```python
from pushup_counter import count_video

result = count_video("workout.mp4", backend="offline")
if result["status"] == "counted":
    print(result["count"], result["end_times_s"])
else:
    print(result["status"], result.get("estimate"))
```

| Status | Meaning |
|---|---|
| `counted` | At least two methods agree on the count and rep timestamps. Add `count` to the participant's score. Zero is a valid confirmed count. |
| `estimated` | `estimate` holds a provisional count. The confirmed `count` is `None`. |
| `unresolved` | The available evidence is insufficient to confirm a count. |
| `error` | Processing failed. The result includes diagnostic details. |

The call is synchronous. In an async bot handler, use `await asyncio.to_thread(count_video, path, backend="api")` to avoid blocking the event loop.

## Backends

| Backend | Behavior |
|---|---|
| `offline` | Processes the video locally. This is the Python API default. |
| `api` | Sends selected frames and images showing motion over time to the OpenAI API for visual review. Set `OPENAI_API_KEY` in the bot's environment. Use the `model` argument to select a compatible vision model. |
| `codex` | Uses a locally authenticated Codex CLI for visual review. |
| `auto` | Selects an available backend. This is the command-line default. |

Install the `service-tier` extra and set `PUSHUP_REVIEW_SERVICE_TIER=flex` to prefer Flex
for `gpt-6.1-terra`. An explicit capacity or unsupported-tier rejection can switch the same
visual request to Standard once within its original timeout. Use `default` for Standard
only. Leaving the setting unset preserves the original API transport for engine callers.

## Command line

```sh
pushup-count workout.mp4 --backend offline --out .runs/workout.json
pushup-count ./videos --backend api --jobs 2 --out .runs/batch.json
```

The command writes a Markdown summary alongside the JSON report. Use `--audit` for a detailed visual review when running with a model-backed backend.

## What counts as a rep?

A rep ends when the person returns to the upper position after a descent. The engine compares three sources of evidence — joint movement, image motion, and visual model review. At least two must agree on both the total and the time of each ascent.

- **Push-ups with rotation.** The ascent completes the rep. The rotation that follows adds no rep. When a clip shows only a rotation and a single method reports zero, the count remains unresolved.
- **Movement at the frame edge.** If the head or shoulders briefly drop out of view, the engine tracks the descent and the silhouette's return. The visual reviewer checks each cycle independently. A longer absence can hide entire reps and leave the total unresolved.

## Development

Write project documentation and generated reports in English. Run the tests from the repository root. They use synthetic inputs and mock model responses, so the suite runs without private recordings or an API key.

```sh
python -m pip install -e '.[service-tier]'
python -m unittest discover -s tests -v
```
