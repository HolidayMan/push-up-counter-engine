"""Measure one vertical silhouette excursion across a temporary close-up.

The neighbouring wide-angle views must both show the same upper pose as other
motion events. The close-up must actually show the sweep in both directions.
No missing event is filled from the time between repetitions.
"""
import numpy as np


def _shot_cuts(images):
    difference = np.abs(np.diff(images, axis=0))
    mean = difference.mean(axis=(1, 2))
    wide_change = np.quantile(difference, .80, axis=(1, 2)) > 40
    return [int(i + 1) for i in np.flatnonzero(wide_change & (mean > 20))
            if mean[i] > 4 * max(2, np.median(mean[max(0, i-4):i+5]))]


def _edge_turn(shot, fps):
    upper = (shot[0] + shot[-1]) / 2
    displacement = np.abs(shot - upper).mean(axis=(1, 2))
    deepest = int(np.argmax(displacement))
    if deepest < 2 or deepest > len(shot) - 3:
        return None
    contrast = shot[deepest] - upper
    strong = np.abs(contrast) >= 30
    rows = np.flatnonzero(strong.sum(axis=1) >= max(3, .11 * shot.shape[2]))
    if (len(rows) < .24 * shot.shape[1] or rows[-1] < .85 * (shot.shape[1] - 1)
            or np.any(np.diff(rows) > 2)):
        return None
    # A real contour crosses the higher and lower stripes at different times,
    # then crosses them in reverse order. A global exposure change/flashing
    # light can change pixel intensity but has no such vertical progression.
    weights = np.where(strong[rows], contrast[rows], 0)
    by_row = ((shot[:, rows] - upper[rows]) * weights).sum(axis=2) / np.square(weights).sum(axis=1)
    trace = np.clip(by_row, 0, 1).mean(axis=1)
    if max(trace[0], trace[-1]) > .30 or np.abs(np.diff(trace)).sum() > 2.45:
        return None
    half_depth = np.flatnonzero(trace > .55)
    if not len(half_depth) or np.any(np.diff(half_depth) != 1):
        return None
    crossed = by_row > .5
    entering = np.argmax(crossed, axis=0)
    leaving = len(shot) - 1 - np.argmax(crossed[::-1], axis=0)
    band = max(2, len(rows) // 4)
    if (np.median(entering[-band:]) - np.median(entering[:band]) < 1.5
            or np.median(leaving[:band]) - np.median(leaving[-band:]) < 1.5):
        return None
    # Measure how long the lowest visible stripe provides no contour. Even
    # a perfect match to the upper pose cannot resolve a long blind interval.
    at_edge = np.flatnonzero(np.median(by_row[:, -band:], axis=1) > .65)
    if not len(at_edge) or (at_edge[-1] - at_edge[0] + 1) / fps > .65:
        return None
    return deepest


def bridge_edge_cycles(images, events, fps):
    """Return additional motion events with observed endpoints, without merging votes."""
    if len(events) < 2 or len(images) < fps or fps <= 0:
        return []
    pixels = np.asarray(images, dtype=np.float32)
    cuts = _shot_cuts(pixels)
    if len(cuts) < 2:
        return []
    upper = np.median([pixels[round(e["end_s"] * fps)] for e in events], axis=0)
    lower = np.median([pixels[round(e["bottom_s"] * fps)] for e in events], axis=0)
    weight = np.abs(upper - lower)
    weight[weight < 15] = 0
    norm = np.square(weight).sum()
    if not norm:
        return []

    def upper_match(frame):
        return ((np.abs(frame - lower) - np.abs(frame - upper)) * weight).sum() / norm

    added = []
    for left, right in zip(cuts, cuts[1:]):
        if not .40 <= (right - left) / fps <= 4:
            continue
        if any(e["start_s"] < (right - 1) / fps and e["end_s"] > left / fps for e in events):
            continue
        before, after = pixels[left - 1], pixels[right]
        cut_strength = min(np.abs(before - pixels[left]).mean(), np.abs(after - pixels[right - 1]).mean())
        if np.abs(before - after).mean() > .40 * cut_strength:
            continue
        if min(upper_match(before), upper_match(after)) < .45:
            continue
        turn = _edge_turn(pixels[left:right], fps)
        if turn is not None:
            added.append({"start_s": round((left - 1) / fps, 3),
                          "bottom_s": round((left + turn) / fps, 3),
                          "end_s": round(right / fps, 3)})
    return added
