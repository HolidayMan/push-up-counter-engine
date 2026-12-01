"""Choose temporal resolution for a visual reading without passing other counts to the reader."""
from __future__ import annotations

import math


# Limb gestures can be much faster than the interval between consecutive chest
# presses, so keep additional samples even in a slow compound set.
COMPOUND = {"rotation", "spiderman", "mixed"}
VARIANTS = ("rotation", "single_leg", "spiderman", "incline", "decline", "narrow", "wide",
            "standard", "mixed", "other", "unclear")
BLIND_FRAME_INSTRUCTIONS = (
    "Determine form from the frames independently. Compare both knees and feet at the lower and upper "
    "phases of adjacent presses. A knee advancing outward must be traceable relative to the hip and foot. "
    "Separate camera foreshortening from persistent leg elevation or actual alternating leg motion. "
    "Check hand spacing and support height. Mark the first upper press position before the turn if the "
    "body subsequently rotates. A separate gesture, return of the hand, or change of legs adds no press."
)


def _fast_period(motion: dict) -> float | None:
    if motion.get("confidence") not in {"high", "medium"}:
        return None
    if set(motion.get("reasons", [])) - {"weak_endpoint_match"}:
        return None
    ends = motion.get("end_times_s", [])
    if not all(type(t) in (float, int) and math.isfinite(t) for t in ends):
        return None
    if any(b <= a for a, b in zip(ends, ends[1:])):
        return None
    weak = set(motion.get("uncertain_end_times_s", []))
    intervals = []
    sustained = []
    previous = None
    for a, b in zip(ends, ends[1:]):
        period = b - a
        if a in weak or b in weak or not 0.30 <= period <= 8:
            previous = None
            continue
        intervals.append(period)
        if previous is not None:
            sustained.append(max(period, previous))
        previous = period
    if len(intervals) < 3 or not sustained:
        return None
    # The faster fifth captures variable cadence. A short sustained burst also
    # matters even when embedded in a long, much slower set.
    intervals.sort()
    fifth = intervals[max(1, math.ceil(len(intervals) * 0.2) - 1)]
    return min(fifth, min(sustained))


def sampling_plan(timeline: dict, motion: dict) -> dict:
    variant = timeline.get("exercise_variant", "unclear")
    if variant not in VARIANTS or timeline.get("variant_confidence") not in {"medium", "high"}:
        variant = "unclear"
    tempo = timeline.get("tempo", "unknown")
    by_tempo = {"slow": 4, "moderate": 6, "fast": 10, "variable": 10, "unknown": 8}
    if tempo not in by_tempo:
        tempo = "unknown"
    period = _fast_period(motion)
    compound = variant in COMPOUND
    if period is None:
        fps = by_tempo[tempo]
        reason = "visual_tempo" if tempo != "unknown" else "fallback"
    else:
        fps = math.ceil((8 if compound else 6) / period)
        if tempo in {"fast", "variable"}:
            fps = max(8, fps)
        reason = "motion_period"
    fps = min(12, max(6 if compound else 4, fps))
    return {
        "fps": fps,
        "instructions": BLIND_FRAME_INSTRUCTIONS,
        "exercise_variant": variant,
        "tempo": tempo,
        "fast_period_s": round(period, 3) if period is not None else None,
        "reason": reason,
    }


def exercise_profile(timeline: dict, frames: dict | None = None, form: dict | None = None,
                     motion: dict | None = None) -> dict:
    """Combine observed exercise features, preserving uncertainty about the setup."""
    views = {"timeline": timeline, "frames": frames or {}, "form": form or {}}
    profiles = {name: view for name, view in views.items()
                if view.get("exercise_variant") in VARIANTS and view["exercise_variant"] != "unclear"
                and view.get("variant_confidence") in {"high", "medium"}}
    # Front views can project both knees over the moving torso. A weak label
    # requires a coherent alternating lower-phase image region; clear limb
    # trajectories can establish the variant without any motion-map signal.
    region = (motion or {}).get("alternating_region") or {}
    weak_knee = [k for k, v in profiles.items() if v["exercise_variant"] == "spiderman"
                 and v["variant_confidence"] != "high" and region.get("phase") != "bottom"]
    for k in weak_knee:
        del profiles[k]
    labels = {view["exercise_variant"] for view in profiles.values()}
    specific = labels - {"standard"}
    # A grip or support height can coexist with a rotation or knee drive.
    # Choose the feature that changes the repetition phases for sampling.
    dynamic = specific & {"rotation", "spiderman", "single_leg", "mixed"}
    if "other" in labels and len(labels) > 1:
        candidates = set()
    elif dynamic:
        candidates = dynamic
    else:
        candidates = specific or labels
    options = [(name, view) for name, view in profiles.items() if view["exercise_variant"] in candidates]
    if len(candidates) > 1:
        frequencies = {label: sum(view["exercise_variant"] == label for _, view in options) for label in candidates}
        top = max(frequencies.values())
        if top > 1:
            options = [(name, view) for name, view in options if frequencies[view["exercise_variant"]] == top]
        options = [(name, view) for name, view in options if view["variant_confidence"] == "high"]
        if len({v["exercise_variant"] for _, v in options}) > 1:
            options = []
    if not options:
        return {"exercise_variant": "unclear", "variant_confidence": "low",
                "variant_evidence": (form or {}).get("variant_evidence") or (frames or {}).get("variant_evidence") or timeline.get("variant_evidence"),
                "variant_source": None, "tempo": timeline.get("tempo", "unknown")}
    name, view = max(options, key=lambda pair: (pair[1]["variant_confidence"] == "high", ("timeline", "frames", "form").index(pair[0])))
    return {"exercise_variant": view["exercise_variant"], "variant_confidence": view["variant_confidence"],
            "variant_evidence": view.get("variant_evidence"), "variant_source": name,
            "tempo": timeline.get("tempo", "unknown")}
