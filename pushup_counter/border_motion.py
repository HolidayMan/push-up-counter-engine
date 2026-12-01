"""Measure visible crossings of the aperture against a stationary background.

Only reads pixels. An event follows a visible subject out of frame and back to
the inward end of its return. These are movement observations; exercise identity
and the interpretation of cropped cycles belong to the caller.
"""
from pathlib import Path
import subprocess
from typing import NamedTuple

import cv2
import numpy as np


class _Crossings(NamedTuple):
    events: list
    hidden: list
    weak: int
    partial: list
    unbounded: list

    @property
    def measured(self):
        return len(self.events) + len(self.unbounded)


def _empty(reason):
    return {"observed_cycles": 0, "end_times_s": [], "events": [], "confidence": "low",
            "side": None, "reasons": [reason], "hidden_intervals_s": [], "partial_boundaries": [], "unbounded_crossings": []}


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return list(zip(edges[::2], edges[1::2]))


def _scan(score, stripe, fps):
    low, high = np.quantile(score, [.12, .85])
    if high - low < .35:
        return _Crossings([], [], 0, [], [])
    score = np.clip((score - low) / (high - low), 0, 1.4)
    empty = _runs(score < .23)
    events, hidden, weak, partial, unbounded = [], [], 0, [], []
    for i, (start, stop) in enumerate(empty):
        prev = empty[i - 1][1] if i else 0
        nxt = empty[i + 1][0] if i + 1 < len(empty) else len(score)
        before, after = score[prev:start], score[stop:nxt]
        if not len(before):
            partial.append("initial_entry")
        if not len(after):
            partial.append("trailing_exit")
        blind = (stop - start) / fps > .85
        if blind:
            hidden.append([round(int(start) / fps, 3), round(int(stop) / fps, 3)])
        if not len(before) or not len(after) or min(before.max(), after.max()) < .68:
            continue
        # The inward peak is the first frame in its near-maximum plateau,
        # separating completion from an upper hold or the next descent.
        a = prev + np.flatnonzero(before >= before.max() - .055)[-1]
        # Total silhouette area can peak while a shoulder is still entering.
        # Combine it with occupation of the inward stripe to locate the
        # first reached upper position, even when the subject then holds it.
        inward = (after + np.clip(stripe[stop:nxt, 0], 0, 1.4)) * .5
        b = stop + np.flatnonzero(inward >= inward.max() - .055)[0]
        if nxt == len(score) and b == nxt - 1:
            partial.append("unfinished_return")
            continue
        if b - a < 3 or b <= stop:
            weak += 1
            continue
        low_state = np.argmin(score[start:stop]) + start
        # On withdrawal the inner stripe clears first. On re-entry the outer
        # stripe fills first. Discard synchronous changes such as room lighting.
        def crossing_order(segment, leaving):
            state = segment < .40 if leaving else segment > .40
            if not np.all(np.any(state, axis=0)):
                return None
            first = np.argmax(state, axis=0)
            return int(first[1] - first[0]) if leaving else int(first[0] - first[1])
        down = crossing_order(stripe[a:low_state + 1], True)
        up = crossing_order(stripe[low_state:b + 1], False)
        if down is None or up is None or min(down, up) < 0 or max(down, up) < 1:
            weak += 1
            continue
        measured = {"start_s": round(int(a) / fps, 3), "outside_s": round(int(low_state) / fps, 3),
                    "end_s": round(int(b) / fps, 3)}
        if blind:
            unbounded.append(measured)
        else:
            events.append(measured)
    return _Crossings(events, hidden, weak, partial, unbounded)


def measure_border_cycles(images, fps):
    """Return observed crossings, source timestamps, confidence and border diagnostics."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    data = np.asarray(images)
    if data.ndim != 3 or min(data.shape[1:]) < 12:
        raise ValueError("expected grayscale thumbnails with spatial dimensions >= 12")
    if len(data) < 2 * fps:
        return _empty("insufficient_duration")
    pixels = data.astype(np.float32)
    lo, hi = np.quantile(pixels, [.10, .90], axis=0)
    # Subtract global exposure drift measured on the comparatively steady
    # backdrop; this prevents auto-exposure from filling the traced stripes.
    span = hi - lo
    anchors = (span <= np.quantile(span, .50)) & (hi > 20) & (lo < 235)
    if anchors.sum() < .08 * span.size:
        return _empty("insufficient_stable_background")
    offset = np.median(pixels[:, anchors] - np.median(pixels[:, anchors], axis=0), axis=1)
    pixels -= offset[:, None, None]
    lo, hi = np.quantile(pixels, [.10, .90], axis=0)
    span = hi - lo
    dynamic = (span > max(26, .18 * np.quantile(pixels, .95))).astype(np.uint8)
    n, labels, sizes, _ = cv2.connectedComponentsWithStats(dynamic)
    if n < 2:
        return _empty("no_changing_contour")
    mask = labels == 1 + np.argmax(sizes[1:, cv2.CC_STAT_AREA])
    if mask.sum() < .025 * mask.size or mask.sum() < .55 * dynamic.sum() or dynamic.mean() > .53:
        return _empty("movement_not_localized")
    h, w = mask.shape
    y, x = np.nonzero(mask)
    sides = {"bottom": 1 - y / (h - 1), "top": y / (h - 1), "right": 1 - x / (w - 1), "left": x / (w - 1)}
    side, distance = min(sides.items(), key=lambda item: np.mean(item[1]))
    # In a pillarboxed close-up the silhouette may cover most of the aperture.
    # Require proximity to a single edge more strictly in a normal wide shot.
    cross_axis = data if side in {"top", "bottom"} else np.swapaxes(data, 1, 2)
    band = max(1, round(.07 * cross_axis.shape[2]))
    letterboxed = max(np.quantile(cross_axis[:, :, :band], .95),
                      np.quantile(cross_axis[:, :, -band:], .95)) < 12
    near_mass = .48 if letterboxed else .72
    if (np.mean(distance < .38) < near_mass or np.mean(distance > .68) > .20
            or np.quantile(distance, .025) > .09
            or np.ptp(distance) < .14 or np.quantile(distance, .75) > .62):
        return _empty("not_at_aperture_edge")
    inner = (distance >= np.quantile(distance, .48)) & (distance <= np.quantile(distance, .84))
    outer = distance <= np.quantile(distance, .24)
    if not inner.any() or not outer.any():
        return _empty("insufficient_stripe_extent")
    # Two intensity polarities allow both dark and light clothing. Only the
    # foreground polarity shows the ordered crossing from the frame boundary.
    dark = np.clip((hi[mask] - pixels[:, mask]) / span[mask], 0, 1)
    results = []
    for contrast in (dark, 1 - dark):
        score = contrast.mean(axis=1)
        stripe = np.stack((contrast[:, inner].mean(axis=1), contrast[:, outer].mean(axis=1)), axis=1)
        bottom, top = np.quantile(stripe, [.12, .85], axis=0)
        if np.any(top - bottom < .30):
            continue
        stripe = (stripe - bottom) / (top - bottom)
        results.append(_scan(score, stripe, fps))
    if not results:
        return _empty("no_repeated_ordered_crossings")
    events, hidden, weak, partial, unbounded = max(results, key=lambda scan: scan.measured)
    if len(events) + len(unbounded) < 2:
        return _empty("no_repeated_ordered_crossings")
    reasons = []
    if hidden:
        reasons.append("possible_hidden_cycles")
    if weak:
        reasons.append("unresolved_crossings")
    if any(scan.events is not events and len(scan.events) > len(events) * .5 for scan in results):
        reasons.append("ambiguous_foreground_polarity")
    return {"observed_cycles": len(events), "end_times_s": [e["end_s"] for e in events],
            "events": events, "side": side, "confidence": "low" if reasons else "high",
            "reasons": reasons, "hidden_intervals_s": hidden, "partial_boundaries": partial,
            "unbounded_crossings": unbounded}


def measure_border_video(path: Path):
    # Match the motion stage's gray thumbnails without calculating any flow.
    from .motion import FPS, GRID, SIZE

    filters = (f"fps={FPS},scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,"
               f"pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2,setsar=1")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(Path(path).resolve()), "-map", "0:v:0",
           "-an", "-vf", filters, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    frames = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        try:
            while raw := process.stdout.read(SIZE * SIZE):
                if len(raw) != SIZE * SIZE:
                    raise ValueError("Incomplete border-motion frame")
                image = np.frombuffer(raw, np.uint8).reshape((SIZE, SIZE))
                frames.append(cv2.resize(image, (GRID, GRID), interpolation=cv2.INTER_AREA))
            if process.wait():
                raise ValueError("Video decode failed in border-motion analysis")
        finally:
            if process.poll() is None:
                process.kill()
    if not frames:
        return _empty("empty_video")
    return measure_border_cycles(frames, FPS)
