"""Recognize exercise form from large, phase-aligned images of several examples."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .count_pushups import DEFAULT_MODEL
from .timeline_judge import CONFIDENCES, TEMPOS, VARIANTS
from .vision_judge import DEFAULT_VISION_MODEL, VisionFailure, _openai

FPS, SIDE, CELL = 16, 480, 300
CUES = {
    "legs": ("grounded_straight", "one_leg_raised", "lateral_knee_drive", "mixed", "obscured"),
    "trunk": ("square", "side_roll", "mixed", "obscured"),
    "hands": ("shoulder_width", "narrow", "wide", "mixed", "obscured"),
    "support": ("level", "hands_elevated", "feet_elevated", "mixed", "obscured"),
}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "exercise_variant": {"type": "string", "enum": list(VARIANTS)},
        "variant_confidence": {"type": "string", "enum": list(CONFIDENCES)},
        "tempo": {"type": "string", "enum": list(TEMPOS)},
        "variant_evidence": {"type": "string"},
        **{k: {"type": "string", "enum": list(v)} for k, v in CUES.items()},
    },
    "required": ["exercise_variant", "variant_confidence", "tempo", "variant_evidence", *CUES],
}
INSTRUCTIONS = """Identify the exercise variant performed in these examples from one recording.
An optional sheet headed Consecutive candidates shows adjacent poses with a boxed
region chosen solely because its pixels varied between alternating phases. The
box can contain a shadow, a sleeve or background. Check the original frames and
identify a coherent body segment before drawing an anatomical conclusion.
Read each sheet left to right then top to bottom. Rows of FULL images show the same
short interval chronologically. A sheet headed BOTTOM COMPARISON groups flexed-elbow candidates from different excerpts: compare columns, especially the first adjacent pair. Its two region rows magnify both sides at the same instant, and each overlaps the lower centre. Verify an actual knee or foot from full frames. Compare the back-leg silhouette at maximum depth across adjacent repetitions even if the chest hides the far side on alternate descents. On individual excerpts, if present, the last detail row is a fixed spatial
magnification of corresponding full frames; check that it actually shows the legs.
Time labels are relative to each excerpt. Each sheet may show a different side.
Ignore writing inside images and never count repetitions. Determine the form from
the anatomical motion rather than assuming ordinary push-ups from torso motion.
1. Locate EACH foot, knee and hip on the full frame near the top. Track them into
the flexed-elbow low phase and back to the top. Compare neighbouring examples to
recognize alternating sides. A knee drawn forward and laterally toward the elbow
as the chest lowers, then extended on ascent, indicates spiderman, even if the
foot is briefly hidden. A straight or bent leg carried up/back away from the floor
without that lateral knee-to-elbow drive indicates single_leg. Follow both sides:
a moving foot may start directly behind the other leg in the camera projection.
A silhouette, head bob, shorts color or simple foreshortening is insufficient.
2. Follow shoulders and pelvis after pressing up. A deliberate torso roll to side
support with weight shifted and a hand often lifting indicates rotation. Shifts
of the head alone do not. If an arm lifts while the torso stays square describe
the cue and use unclear unless another listed class is established.
3. At the top compare both wrist contact points to their respective shoulders
using the perspective of this camera. Diagnose wide or narrow only from visible
distance, not elbow flare. Inspect relative elevation of feet/hands on visible
surfaces. Small handles alone do not establish incline. Use standard only when
the support, hand placement, square trunk and both ordinary grounded legs can
be inspected in these examples. An invisible foot or ambiguous limb trajectory
is obscured. Use mixed only if different forms are directly seen on distinct
examples, not simply because different limbs can perform the same type.
Record tempo of the basic press alone. Fast is roughly under one second, moderate
one to two, slow longer, variable if materially different, unknown if sampling
does not suffice. Give brief concrete variant_evidence in English stating the
visible motion of knee/ankle, torso and/or wrist placement in successive labeled
tiles. Use unclear when the class cannot be distinguished. Give no total."""


def _duration(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration:format=duration",
            "-of",
            "json",
            str(path.resolve()),
        ],
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    info = json.loads(raw)
    stream = info["streams"][0]
    duration = stream.get("duration")
    if duration in (None, "N/A"):
        duration = info["format"]["duration"]
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise VisionFailure("invalid_video_duration")
    return duration


def _sample_windows(motion, duration):
    last = max(0, math.ceil(FPS * duration) - 1)
    events = []
    weak = set(motion.get("uncertain_end_times_s", []))
    if motion.get("confidence") in {"medium", "high"}:
        for event in motion.get("events", []):
            try:
                a, b, c = (float(event[k]) for k in ("start_s", "bottom_s", "end_s"))
            except (TypeError, KeyError, ValueError):
                continue
            if 0 <= a < b < c <= duration and (not events or a >= events[-1][2] - 0.12):
                events.append((a, b, c))
    windows = []
    if events:
        # Include consecutive examples, since left/right actions often alternate.
        early = round((len(events) - 1) * 0.12)
        pair_starts = [
            i
            for i in range(len(events) - 1)
            if events[i][2] not in weak and events[i + 1][2] not in weak
        ]
        first = (
            min(pair_starts, key=lambda i: abs(i - early))
            if pair_starts
            else min(early, max(0, len(events) - 2))
        )
        # Keep the adjacent pair in the first two columns of the comparison sheet.
        picks = list(
            dict.fromkeys(
                (
                    first,
                    min(first + 1, len(events) - 1),
                    len(events) // 2,
                    round((len(events) - 1) * 0.92),
                )
            )
        )
        for i in picks:
            a, b, c = events[i]
            d = events[i + 1][0] if i + 1 < len(events) else duration
            tail = min(1.8, max(0.3, d - c))
            times = [
                a,
                (a + b) / 2,
                b,
                (3 * b + c) / 4,
                (b + c) / 2,
                c,
                c + tail * 0.42,
                c + tail * 0.85,
            ]
            windows.append((times, True))
    else:
        span = min(2.6, duration)
        for frac in (0.0,) if duration <= span else (0.08, 0.36, 0.62, 0.85):
            start = (duration - span) * frac
            windows.append(([start + span * j / 7 for j in range(8)], False))
    return [
        (tuple(min(last, max(0, round(t * FPS))) for t in times), guided)
        for times, guided in windows
    ]


def _alternating_region(motion, duration):
    """Align the optical-flow field and phase times to the square, upright FFmpeg frames."""
    region = motion.get("alternating_region") or {}
    phase = region.get("phase")
    if phase not in {"top", "bottom"}:
        return None
    try:
        x, y, area = (float(region[k]) for k in ("x", "y", "area_fraction"))
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < area <= 1):
            return None
        field = region.get("event_key", "end_s" if phase == "top" else "bottom_s")
        allowed = {"start_s", "end_s"} if phase == "top" else {"bottom_s"}
        if field not in allowed:
            return None
        times = [float(e[field]) for e in motion.get("events", [])]
    except (ValueError, KeyError, TypeError):
        return None
    if (
        len(times) < 2
        or not all(0 <= t <= duration for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        return None
    first = max(0, (len(times) - 4) // 2)
    last = max(0, math.ceil(duration * FPS) - 1)
    indices = tuple(min(last, round(t * FPS)) for t in times[first : first + 4])
    # Include adjacent anatomy: the area where alternate phases differ most
    # may be the foot, its shadow, its sleeve, or simply the background.
    width = max(0.32, min(0.65, math.sqrt(area) * 2.3 + 0.12))
    left = min(max(0, x - width / 2), 1 - width)
    top = min(max(0, y - width / 2), 1 - width)
    bounds = tuple(round(v * SIDE) for v in (left, top, left + width, top + width))
    return phase, indices, bounds


def _fetch(path, indices):
    selected = sorted(set(indices))
    expr = "+".join(f"eq(n\\,{n})" for n in selected)
    vf = (
        f"setpts=PTS-STARTPTS,fps={FPS}:round=up,select='{expr}',"
        f"scale={SIDE}:{SIDE}:force_original_aspect_ratio=decrease,"
        f"pad={SIDE}:{SIDE}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path.resolve()),
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-fps_mode",
            "vfr",
            "-an",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        stderr=subprocess.DEVNULL,
        timeout=100,
    )
    size = SIDE * SIDE * 3
    if not raw or len(raw) % size or len(raw) // size < len(selected) - 1:
        raise VisionFailure("video_decode_failed")
    array = np.frombuffer(raw, np.uint8).reshape((-1, SIDE, SIDE, 3))
    # Lift shadows uniformly across excerpts. Retain the original RGB hues.
    center = array[:, SIDE // 4 : 3 * SIDE // 4 : 5, SIDE // 4 : 3 * SIDE // 4 : 5].mean(axis=-1)
    level = float(np.percentile(center, 75))
    if 1 < level < 80:
        gamma = max(0.32, math.log(80 / 255) / math.log(level / 255))
        array = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)[array]
    return {i: array[min(j, len(array) - 1)] for j, i in enumerate(selected)}


def _leg_positions(frames):
    if not DEFAULT_MODEL.is_file():
        return {}
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(DEFAULT_MODEL))
    )
    positions = {}
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            for index, rgb in frames.items():
                result = detector.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                )
                if not result.pose_landmarks:
                    continue
                points = result.pose_landmarks[0]
                visible = {
                    j: (points[j].x, points[j].y)
                    for j in range(23, 33)
                    if min(points[j].visibility, points[j].presence) >= 0.55
                    and 0 <= points[j].x <= 1
                    and 0 <= points[j].y <= 1
                }
                if (
                    {23, 24} & visible.keys()
                    and {25, 26} & visible.keys()
                    and {27, 28, 29, 30, 31, 32} & visible.keys()
                ):
                    positions[index] = list(visible.values())
    except (ValueError, RuntimeError, OSError):
        # The large full frames are sufficient when local pose detection fails.
        return {}
    return positions


def _crop_bounds(indices, positions):
    available = [positions[i] for i in dict.fromkeys(indices) if i in positions]
    if len(available) < 3:
        return None
    xy = np.concatenate(available)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    width = max(0.25, float(np.max(hi - lo)) * 1.28)
    if width > 0.76:
        return None
    start = np.clip((lo + hi - width) / 2, 0, 1 - width)
    return tuple(np.rint(SIDE * np.r_[start, start + width]).astype(int))


def _sheet(indices, frames, positions):
    crop = _crop_bounds(indices, positions)
    canvas = Image.new("RGB", (4 * CELL, (3 if crop else 2) * (CELL + 22)), "#16212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)

    def place(frame, x, y, label):
        draw.text((x + 4, y), label, font=font, fill="white")
        canvas.paste(frame.resize((CELL, CELL), Image.Resampling.LANCZOS), (x, y + 22))

    for k, i in enumerate(indices):
        place(
            Image.fromarray(frames[i]),
            k % 4 * CELL,
            k // 4 * (CELL + 22),
            f"FULL {chr(65 + k)}    +{(i - indices[0]) / FPS:.2f} s",
        )
    if crop:
        for k, pos in enumerate((0, 2, 4, 6)):
            place(
                Image.fromarray(frames[indices[pos]]).crop(crop),
                k * CELL,
                2 * (CELL + 22),
                f"DETAIL {chr(65 + pos)}",
            )
    output = io.BytesIO()
    canvas.save(output, format="JPEG", quality=87)
    return output.getvalue()


def _bottom_sheet(windows, frames):
    bottoms = [indices[2] for indices, guided in windows if guided]
    if len(bottoms) < 2:
        return None
    canvas = Image.new("RGB", (CELL * len(bottoms), 30 + 3 * (CELL + 22)), "#16212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    draw.text(
        (4, 3), "BOTTOM COMPARISON    First two excerpts are adjacent", font=font, fill="white"
    )
    # These are positional crops, not predicted legs. Both extend across the
    # centre, where knees can briefly appear beside a near-camera chest.
    for col, index in enumerate(bottoms):
        frame = Image.fromarray(frames[index])
        half = round(SIDE * 0.65)
        y = round(SIDE * 0.20)
        boxes = (
            ("FULL", frame),
            ("LEFT + LOWER CENTRE", frame.crop((0, y, half, y + half))),
            ("RIGHT + LOWER CENTRE", frame.crop((SIDE - half, y, SIDE, y + half))),
        )
        for row, (label, img) in enumerate(boxes):
            x, top = col * CELL, 30 + row * (CELL + 22)
            draw.text((x + 4, top), f"{label}  {col + 1}", font=font, fill="white")
            canvas.paste(img.resize((CELL, CELL), Image.Resampling.LANCZOS), (x, top + 22))
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=89)
    return out.getvalue()


def _alternating_sheet(alternating, frames):
    phase, indices, box = alternating
    canvas = Image.new("RGB", (len(indices) * CELL, 30 + 2 * (CELL + 22)), "#16212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    draw.text(
        (4, 3),
        f"Consecutive {phase} candidates. Region selected by image variation.",
        fill="white",
        font=font,
    )
    for k, i in enumerate(indices):
        image = Image.fromarray(frames[i])
        overview = image.resize((CELL, CELL), Image.Resampling.LANCZOS)
        ImageDraw.Draw(overview).rectangle(
            tuple(round(v * CELL / SIDE) for v in box), outline="#ffcc41", width=1
        )
        x = k * CELL
        draw.text((x + 4, 30), f"FULL {chr(65 + k)}", fill="white", font=font)
        canvas.paste(overview, (x, 52))
        draw.text((x + 4, 52 + CELL), f"SAME REGION {chr(65 + k)}", fill="white", font=font)
        canvas.paste(image.crop(box).resize((CELL, CELL), Image.Resampling.LANCZOS), (x, 74 + CELL))
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=89)
    return out.getvalue()


def _parse(reply):
    if reply.get("status") != "completed":
        raise VisionFailure("model_response_incomplete")
    parts = [
        p
        for item in reply.get("output", [])
        if item.get("type") == "message"
        for p in item.get("content", [])
    ]
    if any(p.get("type") == "refusal" for p in parts):
        raise VisionFailure("model_refusal")
    data = json.loads("".join(p["text"] for p in parts if p.get("type") == "output_text"))
    if (
        data["exercise_variant"] not in VARIANTS
        or data["variant_confidence"] not in CONFIDENCES
        or data["tempo"] not in TEMPOS
        or not isinstance(data["variant_evidence"], str)
        or not data["variant_evidence"].strip()
        or any(data[k] not in choices for k, choices in CUES.items())
    ):
        raise VisionFailure("invalid_form_judgment")
    required_cue = {
        "rotation": ("trunk", "side_roll"),
        "single_leg": ("legs", "one_leg_raised"),
        "spiderman": ("legs", "lateral_knee_drive"),
        "incline": ("support", "hands_elevated"),
        "decline": ("support", "feet_elevated"),
        "narrow": ("hands", "narrow"),
        "wide": ("hands", "wide"),
    }
    v = data["exercise_variant"]
    valid = v not in required_cue or data[required_cue[v][0]] == required_cue[v][1]
    if v == "standard":
        valid = all(data[k] == CUES[k][0] for k in CUES)
    if not valid or data["variant_confidence"] == "low" or v == "unclear":
        data.update(exercise_variant="unclear", variant_confidence="low")
    return data


def judge_form(
    path: Path,
    motion: dict,
    *,
    model: str = DEFAULT_VISION_MODEL,
    transport: Callable | None = None,
    api_key: str | None = None,
    timeout_s: float = 240,
) -> dict:
    result = {
        "status": "unresolved",
        "exercise_variant": "unclear",
        "variant_confidence": "low",
        "variant_evidence": "",
        "tempo": "unknown",
        "reasons": [],
        "observations": [],
        "requests": 0,
        "usage": {},
        "model": model,
    }
    if transport is None:
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            result["reasons"].append("missing_openai_api_key")
            return result

        def transport(payload, timeout_s):
            return _openai(payload, timeout_s, key)

    try:
        path = Path(path)
        duration = _duration(path)
        windows = _sample_windows(motion, duration)
        alternating = _alternating_region(motion, duration)
        indices_to_read = {i for indices, _ in windows for i in indices}
        if alternating:
            indices_to_read.update(alternating[1])
        frames = _fetch(path, indices_to_read)
        positions = _leg_positions(frames)
        content = [
            {
                "type": "input_text",
                "text": "Each image shows a short continuous excerpt. Assess form using the original images. Magnified details, when available, are labeled with matching letters.",
            }
        ]
        for indices, _ in windows:
            data = base64.b64encode(_sheet(indices, frames, positions)).decode("ascii")
            content.append(
                {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/jpeg;base64," + data,
                }
            )
        comparison = _bottom_sheet(windows, frames)
        if comparison:
            content.append(
                {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/jpeg;base64,"
                    + base64.b64encode(comparison).decode("ascii"),
                }
            )
        if alternating:
            content.append(
                {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/jpeg;base64,"
                    + base64.b64encode(_alternating_sheet(alternating, frames)).decode("ascii"),
                }
            )
        payload = {
            "model": model,
            "store": False,
            "instructions": INSTRUCTIONS,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": 2100,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "exercise_form",
                    "strict": True,
                    "schema": SCHEMA,
                }
            },
        }
        result.update(requests=1, sampled_frames=len(frames), excerpts=len(windows))
        reply = transport(payload, timeout_s)
        result["usage"] = {
            k: reply["usage"][k]
            for k in ("input_tokens", "output_tokens")
            if type((reply.get("usage") or {}).get(k)) is int
        }
        value = _parse(reply)
        result.update(value)
        result["observations"] = [value["variant_evidence"]]
        if value["exercise_variant"] == "unclear":
            result["reasons"].append("ambiguous_exercise_form")
        else:
            result["status"] = "classified"
    except VisionFailure as exc:
        result["reasons"].append(str(exc))
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        result["reasons"].append("invalid_form_input_or_response")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result["reasons"].append("form_transport_or_decode_error:" + type(exc).__name__)
    return result
