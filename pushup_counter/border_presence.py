"""Measure visible excursions of a silhouette through a fixed image boundary.

The result is a count of image events. Anatomical exercise classification is a
separate problem. No pose landmarks, optical flow, cadence extrapolation or
external event proposals are used.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

FPS = 16
SIDE = 112
MAX_SECONDS = 180


def _unresolved(reason):
    return {
        "method": "border_presence",
        "status": "unresolved",
        "confidence": "low",
        "observed_cycles": None,
        "events": [],
        "end_times_s": [],
        "edge": None,
        "extended_absence_intervals_s": [],
        "limitations": [reason],
    }


def _background(frames):
    """Estimate the repeatedly exposed colour of each pixel from its modal luma."""
    samples = frames[:: max(1, math.ceil(len(frames) / 140))]
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in samples])
    height, width = gray.shape[1:]
    indices = np.arange(height * width)
    hist = np.zeros((len(indices), 32), np.int16)
    for sample in gray:
        hist[indices, sample.ravel() // 8] += 1
    # Three overlapping bins avoid splitting a reliable colour on a bin edge.
    hist = np.pad(hist, ((0, 0), (1, 1)))
    cluster = (hist[:, :-2] + hist[:, 1:-1] + hist[:, 2:]).argmax(axis=1)
    target = cluster.reshape(height, width) * 8 + 4
    near = abs(gray.astype(np.int16) - target) <= 12
    n = near.sum(axis=0)
    bg = (samples * near[..., None]).sum(axis=0) / np.maximum(n[..., None], 1)
    # A missing cluster is only possible when a very short clip has atypical
    # colours; using the first frame keeps all outputs finite.
    bg[n == 0] = samples[0][n == 0]
    return np.round(bg).astype(np.int16), gray


def _field(gray):
    """Exclude stationary black or white mattes touching the physical frame."""
    lo, hi = np.quantile(gray, [0.05, 0.95], axis=0)
    matte = ((hi < 13) | (lo > 247)) & (hi - lo < 5)
    _, components = cv2.connectedComponents(matte.astype(np.uint8))
    rim = np.unique(
        np.concatenate(
            [components[0], components[-1], components[:, 0], components[:, -1]]
        )
    )
    return ~np.isin(components, rim[rim != 0])


def _edge_bands(field):
    y, x = np.indices(field.shape)
    fy, fx = np.where(field)
    u = (x - fx.min()) / max(1, np.ptp(fx))
    v = (y - fy.min()) / max(1, np.ptp(fy))
    kernel = np.ones((5, 5), np.uint8)
    inside = cv2.erode(
        field.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    rim = field & ~inside.astype(bool)
    return {
        name: rim & zone
        for name, zone in (
            ("bottom", (v >= 0.68) & (v - 0.5 >= abs(u - 0.5) * 0.8)),
            ("top", (v <= 0.32) & (0.5 - v >= abs(u - 0.5) * 0.8)),
            ("left", (u <= 0.32) & (0.5 - u >= abs(v - 0.5) * 0.8)),
            ("right", (u >= 0.68) & (u - 0.5 >= abs(v - 0.5) * 0.8)),
        )
    }


def _runs(mask):
    return np.flatnonzero(
        np.diff(np.asarray(mask, np.int8), prepend=0, append=0)
    ).reshape(-1, 2)


def _cycles(areas, fps):
    """Detect complete high → low → high occupancy cycles; no periodic filling."""
    trace = np.convolve(
        np.pad(areas, (1, 1), mode="edge"), [0.2, 0.6, 0.2], mode="valid"
    )
    empty, full = np.quantile(trace, [0.12, 0.82])
    swing = full - empty
    if swing < 0.009 or empty > 0.42 * full:
        return None
    low = empty + 0.20 * swing
    high = empty + 0.57 * swing
    intervals = [
        (int(a), int(b))
        for a, b in _runs(trace <= low)
        if b - a >= max(2, round(0.10 * fps))
    ]
    if len(intervals) < 2:
        return None
    high_segments = []
    previous_end = 0
    for start, stop in [*intervals, (len(trace), len(trace))]:
        if start > previous_end and trace[previous_end:start].max() >= high:
            segment = trace[previous_end:start]
            high_segments.append((previous_end, start, float(segment.max())))
        previous_end = stop
    if len(high_segments) < 3:
        return None
    peaks = []
    for i, (left, right, summit) in enumerate(high_segments):
        # A person may approach the lens after returning to their high pose.
        # Timestamp the first return to the characteristic local high state;
        # approaching the camera or standing up afterwards adds no excursion.
        neighbours = [
            v
            for j, (a, b, v) in enumerate(high_segments)
            if j != i and abs(i - j) <= 3 and a > 0 and b < len(trace)
        ]
        typical_high = float(np.median(neighbours)) if neighbours else summit
        if (left == 0 or right == len(trace)) and summit < empty + 0.85 * (
            typical_high - empty
        ):
            # A recording starting mid-descent or stopping mid-ascent may
            # cross the entry threshold without showing the normal high pose.
            continue
        top = min(summit, typical_high)
        reached = np.flatnonzero(trace[left:right] >= top - 0.06 * (top - empty))
        peaks.append(left + int(reached[0]))
    events, hidden = [], []
    for first, last in zip(peaks, peaks[1:]):
        if last - first < 0.33 * fps:
            continue
        minima = [(a, b) for a, b in intervals if first < b and a < last]
        if not minima:
            continue
        a, b = max(minima, key=lambda gap: gap[1] - gap[0])
        events.append(
            {
                "start_s": round(first / fps, 3),
                "minimum_s": round((a + b - 1) / (2 * fps), 3),
                "end_s": round(last / fps, 3),
                "low_interval_s": [round(a / fps, 3), round(b / fps, 3)],
            }
        )
    if len(events) < 2:
        return None
    periods = [e["end_s"] - e["start_s"] for e in events]
    typical = float(np.median(periods))
    for a, b in intervals:
        if (b - a) / fps >= max(0.65, typical * 0.85):
            hidden.append([round(a / fps, 3), round(b / fps, 3)])
    # The method does not invent an earlier or subsequent crest at the ends.
    return {
        "events": events,
        "peaks": peaks,
        "low": low,
        "high": high,
        "swing": float(swing),
        "empty": float(empty),
        "full": float(full),
        "hidden": hidden,
        "typical_period": typical,
    }


def track_border_presence(frames, fps=FPS):
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frames")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive fps")
    if len(frames) < 2 * fps:
        return _unresolved("insufficient_duration")
    background, gray = _background(frames)
    field = _field(gray)
    area = int(field.sum())
    if area < frames.shape[1] * frames.shape[2] * 0.08:
        return _unresolved("no_visible_field")
    bands = _edge_bands(field)
    areas = {name: [] for name in bands}
    footprints = {name: np.zeros(field.shape, np.float32) for name in bands}
    counts = np.zeros(field.shape, np.int32)
    kernel = np.ones((3, 3), np.uint8)
    for frame in frames:
        difference = frame.astype(np.int16) - background
        # A camera exposure shift affects the whole view. Correct its common
        # colour offset before measuring local silhouettes.
        offset = np.median(difference[field][::8], axis=0)
        changed = (abs(difference - offset).max(axis=-1) >= 24) & field
        mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask[~field] = 0
        counts += mask
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for edge, band in bands.items():
            contacts = np.bincount(labels[band], minlength=len(stats))
            eligible = np.flatnonzero(
                (contacts >= max(2, int(band.sum() * 0.012)))
                & (stats[:, cv2.CC_STAT_AREA] >= area * 0.002)
            )
            eligible = eligible[eligible != 0]
            if eligible.size:
                # The sum covers shirt, face and hair when appearance separates
                # them into adjacent components at the same physical edge.
                pixels = np.isin(labels, eligible)
                footprints[edge] += pixels
                areas[edge].append(float(pixels.sum() / area))
            else:
                areas[edge].append(0.0)
    stable = np.mean(counts[field] / len(frames) < 0.07)
    if stable < 0.45:
        return _unresolved("unstable_background")
    options = []
    y, x = np.where(field)
    bounds = {
        "bottom": (np.indices(field.shape)[0], y),
        "top": (-np.indices(field.shape)[0], -y),
        "right": (np.indices(field.shape)[1], x),
        "left": (-np.indices(field.shape)[1], -x),
    }
    for edge, series in areas.items():
        phases = _cycles(series, fps)
        if phases is None:
            continue
        weight = footprints[edge]
        # If nearly all the moving area lies in the centre of the video, a
        # waving arm touching the rim once is not a recurring edge silhouette.
        coords, axis = bounds[edge]
        depth = float(
            (((coords - axis.min()) / max(1, np.ptp(axis))) * weight).sum()
            / max(1, weight.sum())
        )
        if depth < 0.66 or phases["full"] > 0.52:
            continue
        dominance = float(weight.sum() / max(1, counts.sum()))
        if dominance < 0.42:
            continue
        score = phases["swing"] * depth * dominance
        options.append((score, edge, phases, depth, dominance))
    if not options:
        return _unresolved("no_recurring_edge_excursion")
    score, edge, fit, depth, dominance = max(options, key=lambda p: p[0])
    events = fit["events"]
    limitations = ["silhouette_does_not_identify_exercise"]
    if fit["hidden"]:
        limitations.append("extended_low_visibility")
    return {
        "method": "border_presence",
        "status": "measured",
        "confidence": "medium",
        "edge": edge,
        "observed_cycles": len(events),
        "end_times_s": [e["end_s"] for e in events],
        "events": events,
        "crest_times_s": [round(k / fps, 3) for k in fit["peaks"]],
        "extended_absence_intervals_s": fit["hidden"],
        "limitations": limitations,
        "evidence": {
            "stable_background_fraction": round(float(stable), 3),
            "changing_pixels_at_edge_fraction": round(dominance, 3),
            "centroid_toward_edge": round(depth, 3),
            "low_occupancy_fraction": round(fit["empty"], 4),
            "high_occupancy_fraction": round(fit["full"], 4),
            "typical_cycle_s": round(fit["typical_period"], 3),
            "sample_fps": fps,
        },
    }


def scan_border_presence(path):
    vf = (
        f"setpts=PTS-STARTPTS,fps={FPS}:round=up,scale={SIDE}:{SIDE}:force_original_aspect_ratio=decrease,"
        f"pad={SIDE}:{SIDE}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(Path(path).resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        vf,
        "-frames:v",
        str(MAX_SECONDS * FPS + 1),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=180)
    if len(raw) % (SIDE * SIDE * 3) or not raw:
        raise ValueError("Incomplete RGB frame data")
    frames = np.frombuffer(raw, np.uint8).reshape((-1, SIDE, SIDE, 3))
    if len(frames) > MAX_SECONDS * FPS:
        return _unresolved("duration_limit")
    return track_border_presence(frames)
