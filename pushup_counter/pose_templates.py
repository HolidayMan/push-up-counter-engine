"""Recognize recurring poses using phase examples taken from the same clip."""
from __future__ import annotations

from itertools import groupby

import numpy as np


def _shoulder_dips(signal, fps):
    """Return pairs of frame indices for an observed high and subsequent low pose."""
    signal = signal.copy()
    valid = np.flatnonzero(np.isfinite(signal))
    for left, right in zip(valid[:-1], valid[1:]):
        if 1 < right - left <= 1 + round(fps * 0.375):
            signal[left:right + 1] = np.linspace(signal[left], signal[right], right - left + 1)

    smooth = signal.copy()
    if len(signal) >= 3:
        windows = np.lib.stride_tricks.sliding_window_view(signal, 3)
        smooth[1:-1] = np.where(np.isfinite(windows).all(axis=1),
                                 np.median(windows, axis=1), smooth[1:-1])
    ranges = []
    for start in range(0, len(signal), max(1, round(fps / 2))):
        window = smooth[start:start + round(2.5 * fps)]
        values = window[np.isfinite(window)]
        if len(values) >= fps:
            ranges.append(np.ptp(values))
    if not ranges:
        return []
    amplitude = max(0.04, 0.38 * np.quantile(ranges, 0.70))

    dips = []
    for visible, indices in groupby(range(len(smooth)), lambda k: np.isfinite(smooth[k])):
        if not visible:
            continue
        top = bottom = next(indices)
        descending = False
        for k in indices:
            if descending:
                if smooth[k] >= smooth[bottom]:
                    bottom = k
                elif smooth[bottom] - smooth[k] >= amplitude:
                    dips.append((top, bottom))
                    top = k
                    descending = False
            elif smooth[k] <= smooth[top]:
                top = k
            elif smooth[k] - smooth[top] >= amplitude:
                bottom = k
                descending = True
    return dips


def _phase_examples(landmarks, fps):
    # Seek the same dip in at least two of the nose/shoulder tracks. Occluded
    # joints can switch identity for a few frames, especially in frontal views.
    groups = []
    for joint in (0, 11, 12):
        points = landmarks[:, joint]
        y = points[:, 1]
        valid = (points[:, 3:5] >= 0.4).all(axis=1) & (y >= 0) & (y <= 1)
        for top, bottom in _shoulder_dips(np.where(valid, y, np.nan), fps):
            compatible = [g for g in groups if joint not in g and
                          abs(bottom - np.median([p[1] for p in g.values()])) <= fps * 0.30]
            if compatible:
                group = min(compatible, key=lambda g: abs(bottom - np.median([p[1] for p in g.values()])))
            else:
                group = {}
                groups.append(group)
            group[joint] = (top, bottom)
    examples = []
    for group in groups:
        if len(group) < 2:
            continue
        top, bottom = np.rint(np.median(list(group.values()), axis=0)).astype(int)
        if 1 <= bottom - top <= 3 * fps:
            examples.append((top, bottom))
    return sorted(examples)


def _hand_support(landmarks, top, bottom):
    """A stable wrist below a moving shoulder, with the torso in plank position."""
    poses = landmarks[[top, bottom]]
    for side in (0, 1):
        shoulder = poses[:, 11 + side]
        wrist = poses[:, 15 + side]
        hip = poses[:, 23 + side]
        points = poses[:, [11 + side, 15 + side]]
        if not ((points[:, :, 3:5] >= 0.4).all() and
                (points[:, :, :2] >= 0).all() and (points[:, :, :2] <= 1).all()):
            continue
        if np.min(wrist[:, 1] - shoulder[:, 1]) < 0.025:
            continue
        shoulder_travel = np.linalg.norm(shoulder[1, :2] - shoulder[0, :2])
        wrist_travel = np.linalg.norm(wrist[1, :2] - wrist[0, :2])
        if wrist_travel > 0.045 + 0.55 * shoulder_travel:
            continue
        side_projection = abs(hip[:, 0] - shoulder[:, 0])
        plank = hip[:, 1] - shoulder[:, 1] < 0.85 * side_projection + 0.07
        if (plank & (hip[:, 3:5] >= 0.35).all(axis=1)).any():
            return True
    return False


def _image_phases(frames, examples):
    flat = np.asarray(frames, dtype=np.float32).reshape(len(frames), -1) / 255
    upper, lower = np.asarray(examples).T
    contrast = flat[lower] - flat[upper]
    contrast /= np.maximum(np.linalg.norm(contrast, axis=1, keepdims=True), 1e-6)
    # Retain anatomically seeded descents with a similar appearance change.
    # This rejects setup movements and brief pose-estimator reversals.
    similarity = contrast @ contrast.T
    medoid = np.argmax((similarity > 0.35).sum(axis=0))
    inliers = np.flatnonzero(similarity[medoid] > 0.35)
    if len(inliers) < 4 or len(inliers) < len(examples) * 0.55:
        return None
    top = np.median(flat[upper[inliers]], axis=0)
    bottom = np.median(flat[lower[inliers]], axis=0)
    delta = bottom - top
    weights = abs(delta)
    if np.max(weights) < 0.04:
        return None
    weights[weights < np.max(weights) * 0.10] = 0
    weights /= np.sum(weights)
    separation = np.sqrt(np.dot(delta * delta, weights))
    if separation < 0.04:
        return None
    score = ((flat - top) @ (weights * delta)) / (separation ** 2)
    top_distance = np.sqrt(((flat - top) ** 2) @ weights) / separation
    bottom_distance = np.sqrt(((flat - bottom) ** 2) @ weights) / separation
    return score, top_distance, bottom_distance, inliers


def _upper_pose(landmarks, examples):
    """Allow a change of upper-body rotation at the top of a repetition."""
    upper, lower = np.asarray(examples).T
    votes = np.zeros(len(landmarks), dtype=int)
    for joint in (0, 11, 12):
        points = landmarks[:, joint]
        good = (points[:, 3:5] >= 0.5).all(axis=1) & (points[:, 1] >= 0) & (points[:, 1] <= 1)
        high = points[upper[good[upper]], 1]
        low = points[lower[good[lower]], 1]
        if len(high) < 3 or len(low) < 3:
            continue
        top = np.median(high)
        travel = np.median(low) - top
        if travel > 0.06:
            votes += good & (points[:, 1] <= top + 0.25 * travel)
    return votes >= 2


def _complete_cycles(score, top_distance, bottom_distance, fps, upper_pose=None):
    """Require both known poses in order. Reset across an unrecognizable shot."""
    phase = "unknown"
    last_top = 0
    bottom = 0
    unseen = 0
    off_pattern = []
    ends, bottoms = [], []
    for k, value in enumerate(score):
        if min(top_distance[k], bottom_distance[k]) > 0.92:
            unseen += 1
            if unseen >= round(0.75 * fps):
                phase = "unknown"
                off_pattern.append(k)
            continue
        unseen = 0
        direct_top = value <= 0.30 and top_distance[k] <= 0.59
        rotated_top = (phase == "bottom" and upper_pose is not None and k > 0
                       and upper_pose[k - 1] and upper_pose[k]
                       and value <= 0.42 and top_distance[k] <= 0.70)
        if direct_top or rotated_top:
            if phase == "bottom" and k - last_top >= max(2, round(0.35 * fps)):
                ends.append(k)
                bottoms.append(bottom)
            phase = "top"
            last_top = k
        elif value >= 0.62 and bottom_distance[k] <= 0.56:
            if phase == "top" or (phase == "bottom" and value > score[bottom]):
                phase = "bottom"
                bottom = k
    return ends, bottoms, off_pattern


def propose_pose_templates(landmarks, thumbnails, fps, allow_partial=False):
    """Calibrate only when the clip shows repeated, supported body motion."""
    landmarks = np.asarray(landmarks)
    examples = _phase_examples(landmarks, fps)
    if len(examples) < 4:
        return None
    phases = _image_phases(thumbnails, examples)
    if phases is None:
        return None
    score, top_distance, bottom_distance, inliers = phases
    supported = sum(_hand_support(landmarks, *examples[i]) for i in inliers)
    partial_support = supported < max(3, len(inliers) * 0.45)
    if partial_support and (not allow_partial or supported < 3 or len(inliers) < 6):
        return None
    upper_pose = _upper_pose(landmarks, [examples[i] for i in inliers])
    ends, bottoms, lost = _complete_cycles(score, top_distance, bottom_distance, fps, upper_pose)
    # A marginal color match during setup can resemble the exercise. Require
    # a coincident body dip for those weak matches, keeping clear visual cycles
    # even when joints temporarily disappear.
    pose_bottoms = np.asarray([examples[i][1] for i in inliers])
    accepted = [(end, bottom) for end, bottom in zip(ends, bottoms)
                if score[bottom] >= 0.75 or np.min(abs(pose_bottoms - bottom)) <= 0.5 * fps]
    ends = [end for end, _ in accepted]
    bottoms = [bottom for _, bottom in accepted]
    if len(ends) < 3:
        return None
    incomplete = any(bottoms[0] < k < ends[-1] for k in lost)
    marginal = sum(score[k] < 0.75 for k in bottoms)
    reasons = []
    if incomplete:
        reasons.append("changed_appearance_during_set")
    if partial_support:
        reasons.append("limited_hand_support")
    return {
        "count": None if reasons else len(ends),
        "observed_cycles": len(ends),
        "end_times_s": [k / fps for k in ends],
        "bottom_times_s": [k / fps for k in bottoms],
        "confidence": "low" if reasons else "medium" if marginal else "high",
        "reasons": reasons,
        "template_examples": len(examples),
        "template_inliers": len(inliers),
        "supported_template_pairs": int(supported),
        "marginal_cycles": int(marginal),
    }
