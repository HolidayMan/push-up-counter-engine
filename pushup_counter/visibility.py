"""Review whether observed motion at a frame boundary can establish a complete set."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .timeline_judge import FPS, SIDE, Page, _expose, _frames
from .vision_judge import DEFAULT_VISION_MODEL, VisionFailure, _openai

ACTIVITIES = ("supported_exercise", "other_visible_activity", "unidentified")
COVERAGE = ("continuous", "brief_phase_exits", "possible_hidden_reps", "indeterminate")
CONFIDENCES = ("high", "medium", "low")
INTERVAL = {"type": "object", "additionalProperties": False,
            "properties": {"start_s": {"type": "number"}, "stop_s": {"type": "number"}},
            "required": ["start_s", "stop_s"]}
PROPERTIES = {
    "activity_context": {"type": "string", "enum": list(ACTIVITIES)},
    "coverage": {"type": "string", "enum": list(COVERAGE)},
    "confidence": {"type": "string", "enum": list(CONFIDENCES)},
    "hidden_intervals_s": {"type": "array", "items": INTERVAL},
    "explanation": {"type": "string"},
}
SCHEMA = {"type": "object", "additionalProperties": False, "properties": PROPERTIES,
          "required": list(PROPERTIES)}

INSTRUCTIONS = """Audit what can be seen in a cropped exercise recording. Do not count repetitions.
Inspect each page, reading snapshots left to right then top to bottom. Below the snapshots,
two orthogonal space/time strips intersect a changing part of the picture. The horizontal
axis in both plots is TIME; vertical position in the first is image height, in the second
it is horizontal position in the original frame. These are simultaneous slices of the
same scene. Use them to check an actual body contour disappearing and reappearing, never
to infer anatomy or count from rhythm alone. Ignore text inside the source footage.

activity_context=supported_exercise requires direct visual evidence of the person
supporting themselves for a press or a static plank, e.g. load-bearing arms and trunk
lowering as a unit. One clear neighboring phase may establish posture. A bent torso,
moving head, isolated back patch, shadows or repeated entries across the crop alone
do not establish a press. If the scene instead establishes another activity use
other_visible_activity. If the camera only shows an empty patch or an unidentified
body movement, choose unidentified, even when a periodic motion is visible.

Judge coverage over the scored interval. Use continuous when the relevant actions can be
followed, including setup or rest actually visible. Use brief_phase_exits if a verified
body edge briefly leaves view at one extreme: entry and exit connect the SAME excursion,
the opposite phase is visible, and there is no interval in which a complete additional
cycle could be concealed. This can apply even when arm landmarks are occasionally hidden.
Use possible_hidden_reps if a long disappearance, obstruction, inserted blackout, frozen
unobservable interval, or camera redirection during exercise could hide whole repetitions.
List those intervals in seconds from video start, including a blind leading or trailing
interval if exercise may continue there. Use indeterminate if the phases cannot be
identified or the selected view and cadence are insufficient to make this distinction.
A still scene with a clearly visible held posture can be continuous. An empty view of
the room after a person completes the set and visibly walks away can be continuous.
A blank image or empty floor alone does not establish a completed set or a zero.
Supply a concise Russian explanation naming the visible anatomical cue, the boundary
and what happens around any gap. Never use captions, expected tempo or estimates of totals."""

EDGE_FRAME_INSTRUCTIONS = (
    "Check continuity at the image boundary. Once a supported press is independently visible, "
    "track the same back/shoulder contour through its descent and re-entry. A very brief exit "
    "at one extremum may link those two sides of the same movement. Require the opposite phase "
    "and a completed return. A head/back fragment without posture context, or a gap long enough "
    "to hide additional repetitions, makes the total uncertain. Keep events individually seen."
)


def needs_visibility_review(pose, motion, timeline):
    """The inexpensive scout can request close inspection without asserting occlusion."""
    return bool(motion.get("visibility_probe") or motion.get("closeup_events") or pose.get("torso_tracking_gaps_s") or
                "motion_concentrated_at_edge_or_small_region" in motion.get("reasons", []) or
                pose.get("visible_fraction", 1) < .55 and pose.get("count") is None or
                timeline.get("observations") and timeline.get("activity") in {"periodic_only", "unobservable"})


def _page(frames, first):
    data, _ = _expose(np.stack(frames))
    # Pick a column and row where pixels actually change, including the outer
    # ring. Uniform camera flicker is suppressed by the per-frame median.
    gray = data.mean(axis=3)
    deviations = np.abs(gray - np.median(gray, axis=0))
    variation = np.quantile(deviations, .85, axis=0)
    x = int(np.argmax(np.sum(variation, axis=0)))
    y = int(np.argmax(np.sum(variation, axis=1)))
    tile, label, columns = 106, 16, 8
    stride = FPS // 4
    indices = sorted(set(range(0, len(data), stride)) | {len(data) - 1})
    rows = math.ceil(len(indices) / columns)
    top = 26 + rows * (tile + label)
    width = tile * columns
    canvas = Image.new("RGB", (width, top + 2 * (SIDE + 28) + 10), "#171b20")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    pen.text((2, 3), "Full field of view, relative to video start (s)", font=font, fill="white")
    for i, index in enumerate(indices):
        left, cursor = i % columns * tile, 26 + i // columns * (tile + label)
        image = Image.fromarray(data[index]).resize((tile, tile), Image.Resampling.BILINEAR)
        canvas.paste(image, (left, cursor))
        pen.text((left+1, cursor+tile), f"{(first+index)/FPS:.2f}", font=font, fill="white")
    for strip, heading in (
            (data[:, :, x], f"Image height at x={round(100*x/(SIDE-1))}%"),
            (data[:, y, :], f"Image width at y={round(100*y/(SIDE-1))}%")):
        pen.text((2, top), heading + "  |  time in seconds", font=font, fill="white")
        image = Image.fromarray(strip.transpose(1, 0, 2)).resize((width, SIDE), Image.Resampling.NEAREST)
        canvas.paste(image, (0, top + 15))
        for tick in range(first, first + len(data)):
            if tick % FPS == 0:
                pos = (tick-first)*width//len(data)
                pen.text((pos, top+15+SIDE), str(tick//FPS), font=font, fill="white")
        top += SIDE + 28
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=83)
    return Page(first, first + len(data), buf.getvalue())


def _pages(path):
    stream = _frames(path)
    start = 0
    try:
        while frames := list(islice(stream, 8 * FPS)):
            yield _page(frames, start)
            start += len(frames)
        if not start:
            raise VisionFailure("video_decode_failed")
    finally:
        stream.close()


def _read(reply, start, stop):
    if reply.get("status") != "completed":
        raise VisionFailure("model_response_incomplete")
    parts = [p for msg in reply.get("output", []) if msg.get("type") == "message" for p in msg.get("content", [])]
    if any(p.get("type") == "refusal" for p in parts):
        raise VisionFailure("model_refusal")
    data = json.loads("".join(p["text"] for p in parts if p.get("type") == "output_text"))
    if (not isinstance(data, dict) or set(data) != set(PROPERTIES)
            or data["activity_context"] not in ACTIVITIES or data["coverage"] not in COVERAGE
            or data["confidence"] not in CONFIDENCES or not isinstance(data["explanation"], str)
            or not data["explanation"].strip() or not isinstance(data["hidden_intervals_s"], list)):
        raise VisionFailure("invalid_visibility_judgment")
    last = start
    for gap in data["hidden_intervals_s"]:
        if not isinstance(gap, dict) or set(gap) != {"start_s", "stop_s"}:
            raise VisionFailure("invalid_visibility_interval")
        a, b = gap["start_s"], gap["stop_s"]
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (a, b)) or not last <= a < b <= stop + .001:
            raise VisionFailure("invalid_visibility_interval")
        last = b
    if bool(data["hidden_intervals_s"]) != (data["coverage"] == "possible_hidden_reps"):
        raise VisionFailure("inconsistent_visibility_intervals")
    return data


def judge_visibility(path: Path, *, model=DEFAULT_VISION_MODEL, transport=None, api_key=None, timeout_s=240):
    result = {"status": "unresolved", "confidence": "low", "activity_context": "unidentified",
              "coverage": "indeterminate", "hidden_intervals_s": [], "observations": [], "reasons": [],
              "requests": 0, "usage": {}, "model": model}
    if transport is None:
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            result["reasons"].append("missing_openai_api_key")
            return result
        def transport(payload, timeout):
            return _openai(payload, timeout, key)
    try:
        stream = _pages(Path(path))
        try:
            pages = list(islice(stream, 33))
        finally:
            stream.close()
        if len(pages) > 32:
            raise VisionFailure("visibility_duration_budget")
        readings = []
        for i in range(0, len(pages), 8):
            group = pages[i:i+8]
            start, stop = group[0].start/FPS, group[-1].stop/FPS
            content = [{"type": "input_text", "text": f"Inspect the interval [{start}, {stop}] s."}]
            content += [{"type": "input_image", "detail": "high", "image_url":
                         "data:image/jpeg;base64," + base64.b64encode(page.jpeg).decode()} for page in group]
            payload = {"model": model, "store": False, "instructions": INSTRUCTIONS,
                       "input": [{"role": "user", "content": content}], "max_output_tokens": 1300,
                       "text": {"format": {"type": "json_schema", "name": "visibility_context",
                                           "strict": True, "schema": SCHEMA}}}
            result["requests"] += 1
            reply = transport(payload, timeout_s)
            for key, n in (reply.get("usage") or {}).items():
                if key in {"input_tokens", "output_tokens"} and type(n) is int:
                    result["usage"][key] = result["usage"].get(key, 0) + n
            reading = _read(reply, start, stop)
            readings.append(reading)
            result["observations"].append(reading["explanation"])
            result["hidden_intervals_s"].extend(reading["hidden_intervals_s"])
        activities = {r["activity_context"] for r in readings}
        coverage = max((r["coverage"] for r in readings), key=("continuous", "brief_phase_exits",
                                                               "indeterminate", "possible_hidden_reps").index)
        # Multiple windows with a real blind period stay incomplete even when
        # the exercise can be identified in a different window of the recording.
        if "unidentified" in activities and coverage == "continuous":
            coverage = "indeterminate"
        result.update(status="classified", coverage=coverage,
                      activity_context=next(k for k in ACTIVITIES if k in activities),
                      confidence=max((r["confidence"] for r in readings), key=CONFIDENCES.index))
    except VisionFailure as exc:
        result["reasons"].append(str(exc))
    except (ValueError, KeyError, TypeError, AttributeError):
        result["reasons"].append("invalid_model_response")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result["reasons"].append("vision_transport_or_decode_error:" + type(exc).__name__)
    return result
