"""Estimate repeated vertical motion in a single-camera exercise clip.

The signal measures movement. Recognition of the activity and limb extension
belongs to the pose/vision stages. No frequency is extrapolated over gaps.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .edge_cycles import bridge_edge_cycles
from .crop_judge import narrow_view_present

FPS = 12
SIZE = 144
GRID = 36


def _extract(path: Path, equalize: bool = False):
    # FFmpeg samples presentation timestamps and applies the rotation metadata.
    video_filter = (
        f"fps={FPS},scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,"
        f"pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path.resolve()),
        "-map", "0:v:0", "-an", "-vf", video_filter,
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    images, vertical = [], []
    previous = None
    equalizer = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4)) if equalize else None
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            while raw := process.stdout.read(SIZE * SIZE):
                if len(raw) != SIZE * SIZE:
                    raise ValueError("Incomplete motion-analysis frame")
                frame = np.frombuffer(raw, np.uint8).reshape((SIZE, SIZE))
                if equalizer is not None:
                    frame = equalizer.apply(frame)
                images.append(cv2.resize(frame, (GRID, GRID), interpolation=cv2.INTER_AREA))
                if previous is not None:
                    flow = cv2.calcOpticalFlowFarneback(previous, frame, None, .5, 3, 17, 3, 5, 1.2, 0)
                    vertical.append(cv2.resize(flow[:, :, 1], (GRID, GRID), interpolation=cv2.INTER_AREA))
                previous = frame
            if process.wait():
                raise ValueError("FFmpeg could not decode the video for motion analysis")
        finally:
            if process.poll() is None:
                process.kill()
    if not images:
        raise ValueError("No motion-analysis frames in video")
    return np.asarray(images), np.asarray(vertical)


@dataclass
class _Stroke:
    direction: int
    start: int
    end: int
    travel: float


def _stroke_pairs(speed: np.ndarray):
    # A dead band tolerates holds at the bottom/top. A pause followed by
    # another stroke in the same direction is a new stroke.
    peak = float(np.quantile(np.abs(speed), .88))
    dead_band = max(.15, peak * .16)
    strokes: list[_Stroke] = []
    for index, value in enumerate(speed):
        if abs(value) < dead_band:
            continue
        sign = 1 if value > 0 else -1
        if not strokes or strokes[-1].direction != sign or index - strokes[-1].end > FPS * .45:
            strokes.append(_Stroke(sign, index, index, 0.))
        strokes[-1].end = index
        strokes[-1].travel += abs(float(value))
    strokes = [s for s in strokes if s.end > s.start and s.travel >= max(1.6, peak * .55)]
    return [
        (down, up) for down, up in zip(strokes, strokes[1:])
        if down.direction == 1 and up.direction == -1
        and up.start - down.end < FPS * 2.7
        and 3 <= up.end - down.start <= FPS * 8
    ]


def _match_phases(images, weights, pairs, same_scene):
    """Match visual states at reversals so walking into position is excluded."""
    starts = np.array([a.start for a, _ in pairs])
    bottoms = np.array([(a.end + b.start + 1) // 2 for a, b in pairs])
    ends = np.array([b.end + 1 for _, b in pairs])
    top = np.median(images[ends], axis=0)
    bottom = np.median(images[bottoms], axis=0)
    difference = np.abs(top - bottom)
    weights = weights * difference
    positive = weights[weights > 0]
    if not positive.size:
        return [], [], 0.
    weights = np.minimum(weights, np.quantile(positive, .85))
    weights /= weights.sum()
    contrast = float(np.sum(difference * weights))
    if contrast < 1:
        return [], [], contrast
    # Positive means more like the high state, negative like the low state.
    pixels = images.astype(np.int16)
    state = ((np.abs(pixels - bottom) - np.abs(pixels - top)) * weights).sum(axis=(1, 2)) / contrast
    events, uncertain = [], []
    typical_travel = np.median([a.travel + b.travel for a, b in pairs])
    for down, low, end, pair in zip(starts, bottoms, ends, pairs):
        ascent = pair[1]
        # Crossing the top position can precede further non-exercise motion.
        up_matches = state[ascent.start:end + 1]
        end_score = state[end]
        if end_score < .15 and up_matches.max() >= .35:
            end = ascent.start + int(np.argmax(up_matches))
            end_score = state[end]
        top_before = float(state[max(0, down-2):down+1].max())
        bottom_score = -float(state[low])
        evidence = min(top_before, bottom_score, end_score)
        # Ordinary setup movement tends to miss both recurring endpoints.
        if np.count_nonzero(same_scene[[down, low, end]]) < 2:
            continue
        matching_endpoints = sum(score >= .18 for score in (top_before, bottom_score, end_score))
        # Depth, clothing and framing may drift across the set. A clear
        # excursion away from two matching top positions can still be counted.
        relative_excursion = min(top_before, end_score) + bottom_score
        unconvincing_trough = bottom_score < .08 and relative_excursion < .45
        small_partial = evidence < .22 and sum(s.travel for s in pair) < .40 * typical_travel
        if unconvincing_trough or matching_endpoints < 2 or small_partial:
            continue
        event = {
            "start_s": round(int(down) / FPS, 3),
            "bottom_s": round(int(low) / FPS, 3),
            "end_s": round(int(end) / FPS, 3),
        }
        events.append(event)
        if evidence < .22:
            uncertain.append(event["end_s"])
    return events, uncertain, contrast


def _failure(reason):
    return {"count": None, "confidence": "low", "end_times_s": [], "events": [], "reasons": [reason]}


def _visibility_probe(images):
    """Measure gaps and stillness before contrast enhancement, independent of AI."""
    y, x = np.ogrid[-1:1:complex(GRID), -1:1:complex(GRID)]
    field = x*x + y*y < .94**2
    data = images[:, field].astype(np.int16)
    if len(data) < FPS:
        return {}
    def intervals(mask, minimum):
        bounds = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
        return [[round(a / FPS, 3), round(b / FPS, 3)] for a, b in bounds.reshape(-1, 2)
                if b - a >= minimum]
    low, high = np.quantile(data, [.01, .99], axis=1)
    flat = intervals(high - low <= 5, max(3, FPS // 3))
    # A stable, sufficiently detailed image across the ENTIRE clip is positive
    # evidence of a lack of motion. A stationary background in part of a moving
    # clip requires semantic inspection for a hold versus an absent exerciser.
    dynamic = (data.max(axis=0) - data.min(axis=0)) > 10
    still_view = not flat and float(np.mean(dynamic)) < .003
    delta = np.diff(data, axis=0)
    quiet = (np.abs(delta) > 5).mean(axis=1) < .003
    interior = [gap for gap in intervals(quiet, math.ceil(FPS * .9))
                if .25 < gap[0] and gap[1] < (len(data) - 1) / FPS - .25]
    result = {}
    if flat:
        result["featureless_intervals_s"] = flat
    if still_view:
        result["stationary_textured_scene"] = True
    elif interior:
        result["quiet_intervals_s"] = interior
    return result


def _alternating_region(images, events):
    """Locate a phase-specific alternating patch for visual inspection."""
    if len(events) < 8:
        return None
    axis = np.linspace(-1, 1, GRID)
    field = axis[:, None] ** 2 + axis[None, :] ** 2 < .94 ** 2
    candidates = []
    for key in ("start_s", "bottom_s", "end_s"):
        indices = [round(e[key] * FPS) for e in events]
        frames = np.stack([
            np.median(images[max(0, i - 1):i + 2], axis=0) for i in indices
        ])
        # Compare each event with both neighbours to suppress gradual drift.
        # Sign alignment preserves an A/B/A/B change across repeated cycles.
        residual = frames[1:-1] - (frames[2:] + frames[:-2]) * .5
        residual[1::2] *= -1
        median = np.median(residual, axis=0)
        deviation = np.median(abs(residual - median), axis=0)
        strength = cv2.GaussianBlur(abs(median), (3, 3), 0)
        noise = cv2.GaussianBlur(deviation, (3, 3), 0)
        mask = field & (strength > 2.5 * np.maximum(8., 1.48 * noise))
        n_labels, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n_labels == 1:
            continue
        label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        area = stats[label, cv2.CC_STAT_AREA] / field.sum()
        if not .012 <= area <= .40:
            continue
        patch = labels == label
        response = np.median(residual[:, patch] * np.sign(median[patch]), axis=1)
        if any(np.mean(part > 8) < .70 for part in np.array_split(response, 2)):
            continue
        x, y = centers[label] / (GRID - 1)
        candidates.append({
            "phase": "bottom" if key == "bottom_s" else "top",
            "event_key": key, "x": round(float(x), 3), "y": round(float(y), 3),
            "area_fraction": round(float(area), 3),
        })
    if not candidates:
        return None
    best = max(candidates, key=lambda row: row["area_fraction"])
    if any(row["phase"] != best["phase"] and row["area_fraction"] * 2 >= best["area_fraction"]
           for row in candidates):
        return None
    return best


def motion_from_frames(images: np.ndarray, vertical: np.ndarray) -> dict:
    if len(vertical) < FPS:
        return _failure("insufficient_motion_frames")
    grid_y, grid_x = np.mgrid[-1:1:complex(GRID), -1:1:complex(GRID)]
    # The outer ring in Telegram video notes often contains a static overlay.
    field = grid_x**2 + grid_y**2 < .96**2
    strength = np.quantile(np.abs(vertical), .75, axis=0)
    pixels = images.astype(np.int16)
    grad_x = np.abs(np.diff(pixels, axis=2, prepend=pixels[:, :, :1])).mean(axis=0)
    grad_y = np.abs(np.diff(pixels, axis=1, prepend=pixels[:, :1])).mean(axis=0)
    textured = field & (grad_x + grad_y > 6)
    background = textured.copy()
    if textured.any():
        background &= strength <= np.quantile(strength[textured], .45)
    camera = np.zeros(len(vertical), dtype=np.float32)
    if background.any():
        camera = np.median(vertical[:, background], axis=1)
    corrected = vertical - camera[:, None, None]
    strength = np.quantile(np.abs(corrected), .75, axis=0)
    phase_mask = field & (strength > max(.13, np.quantile(strength[field], .5)))
    if not phase_mask.any():
        return _failure("no_persistent_local_motion")
    # Stable background patches distinguish picking up the camera after a set
    # from an exercise cycle with similar foreground brightness.
    lo, hi = np.quantile(images, [.15, .85], axis=0)
    variation = hi - lo
    scene = np.median(images, axis=0)
    still = field & (variation <= np.quantile(variation[field], .20)) & (scene > 8)
    same_scene = np.ones(len(images), dtype=bool)
    if still.sum() >= 15:
        drift = np.quantile(np.abs(pixels[:, still] - scene[still]), .80, axis=1)
        same_scene = drift <= max(23., 4 * np.quantile(drift, .65))
    counts, estimates = [], []
    for quantile in (.65, .80, .92):
        moving = field & (strength > max(.18, np.quantile(strength[field], quantile)))
        if not moving.any():
            continue
        trace = np.clip(corrected[:, moving], -9, 9).mean(axis=1)
        speed = np.convolve(trace, [.2, .6, .2], mode="same")
        pairs = _stroke_pairs(speed)
        if len(pairs) < 3:
            continue
        events, uncertain, contrast = _match_phases(images, phase_mask, pairs, same_scene)
        if len(events) < 3:
            continue
        counts.append(len(events))
        estimates.append((quantile, events, uncertain, contrast, float(np.quantile(abs(speed), .90))))
    if not estimates:
        # A short set can still be resolved by a semantic pose or vision model.
        return _failure("insufficient_repeated_visual_states")

    # Use the middle area quantile when available. Alternative areas expose
    # sensitivity to foreground selection, which is propagated as uncertainty.
    _, events, uncertain, contrast, peak_speed = min(estimates, key=lambda e: abs(e[0] - .8))
    strong = np.maximum(0., strength - .4) * field
    mass = strong.sum()
    center_x = float((strong * grid_x).sum() / mass) if mass else 0.
    center_y = float((strong * grid_y).sum() / mass) if mass else 0.
    area = float(((strength > .8) & field).sum() / field.sum())
    camera_speed = float(np.quantile(abs(camera), .90))
    reasons = []
    if max(abs(center_x), abs(center_y)) > .54 or area < .065:
        reasons.append("motion_concentrated_at_edge_or_small_region")
    if camera_speed > max(.65, peak_speed * .50):
        reasons.append("substantial_camera_motion")
    if contrast < 10:
        reasons.append("poor_phase_contrast")
    if len(counts) != 3 or max(counts) != min(counts):
        reasons.append("spatial_masks_disagree")
    if uncertain:
        reasons.append("weak_endpoint_match")
    confidence = "high"
    if reasons:
        confidence = "medium"
    critical_reasons = {
        "motion_concentrated_at_edge_or_small_region",
        "substantial_camera_motion",
        "poor_phase_contrast",
    }
    if critical_reasons.intersection(reasons) or max(counts) - min(counts) > max(2, len(events) * .12):
        confidence = "low"
    result = {
        "count": len(events),
        "confidence": confidence,
        "end_times_s": [e["end_s"] for e in events],
        "events": events,
        "reasons": reasons,
        "uncertain_end_times_s": uncertain,
        "counts_by_spatial_mask": counts,
        "motion_area_fraction": round(area, 3),
        "phase_contrast_gray_levels": round(contrast, 1),
        "camera_speed_px_per_frame_p90": round(camera_speed, 2),
    }
    if confidence != "low":
        region = _alternating_region(images, events)
        if region is not None:
            result["alternating_region"] = region
    return result


def propose_motion(path: Path) -> dict:
    """Return observed descent/ascent cycles and confidence in their timing."""
    path = Path(path)
    images, vertical = _extract(path)
    visibility = _visibility_probe(images)
    if narrow_view_present(images):
        visibility["narrow_aperture"] = True
    grid_y, grid_x = np.mgrid[-1:1:complex(GRID), -1:1:complex(GRID)]
    center = grid_x**2 + grid_y**2 < .87
    sample = images[::max(1, len(images) // 32)]
    scene_brightness = float(np.median(np.quantile(sample[:, center], .90, axis=1)))
    dark = scene_brightness < 45
    if dark:
        images, vertical = _extract(path, equalize=True)
    result = motion_from_frames(images, vertical)
    if result.get("confidence") in {"medium", "high"} and result.get("events"):
        added = bridge_edge_cycles(images, result["events"], FPS)
        if added:
            result["closeup_events"] = added
            result["events"] = sorted(result["events"] + added, key=lambda event: event["end_s"])
            result["end_times_s"] = [event["end_s"] for event in result["events"]]
            result["count"] = len(result["events"])
            result["confidence"] = "medium"
    if visibility:
        result["visibility_probe"] = visibility
    result["low_light_equalization"] = dark
    return result
