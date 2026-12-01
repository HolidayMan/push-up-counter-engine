"""Corroborate complete rep events across three fixed counting methods."""
from itertools import combinations
import math
import statistics

METHODS = ("pose", "motion", "vision")


def event_match(a, b):
    """Match ordered returns within less than half an ordinary rep, with a ceiling for long holds."""
    x, y = a.get("end_times_s", []), b.get("end_times_s", [])
    periods = [v-u for seq in (x, y) for u, v in zip(seq, seq[1:]) if v > u]
    tolerance = max(0.28, min(0.85, 0.46 * statistics.median(periods))) if periods else 0.55
    def nearby_period(seq, k):
        distances = []
        if k:
            distances.append(seq[k] - seq[k-1])
        if k + 1 < len(seq):
            distances.append(seq[k+1] - seq[k])
        return min(distances) if distances else None

    i = j = matches = 0
    used = []
    while i < len(x) and j < len(y):
        # A late slow press or an intervening rotation can shift the time at
        # which different readers recognize the top of the same movement.
        near = [p for p in (nearby_period(x, i), nearby_period(y, j)) if p and p > 0]
        limit = max(.28, min(.85, .46 * statistics.median(near))) if near else tolerance
        used.append(limit)
        delta = x[i] - y[j]
        if abs(delta) <= limit:
            matches += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    score = 2 * matches / (len(x) + len(y)) if x or y else 1.0
    return {"matched": matches, "f1": round(score, 3), "tolerance_s": round(tolerance, 3),
            "tolerance_range_s": [round(min(used), 3), round(max(used), 3)] if used else []}


def eligible(reading):
    count = reading.get("count")
    times = reading.get("end_times_s", [])
    return (type(count) is int and count >= 0 and reading.get("confidence") in {"high", "medium"}
            and reading.get("status", "counted") == "counted"
            and isinstance(times, list) and len(times) == count
            and all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in times)
            and all(a < b for a, b in zip(times, times[1:])))


def agree(a, b):
    return (eligible(a) and eligible(b) and a["count"] == b["count"]
            and event_match(a, b)["matched"] == a["count"])


def vision_vote(evidence):
    """Two representations examined by the same model can contribute one vote."""
    views = {name: evidence[name] for name in ("frames", "timeline") if name in evidence}
    eligible_views = [name for name, result in views.items() if eligible(result)]
    if not eligible_views:
        return {}, "no_eligible_visual_reading" if views else "not_run"
    if len(eligible_views) == 2 and not agree(views["frames"], views["timeline"]):
        return {}, "visual_readings_disagree"
    choice = eligible_views[0]
    # A confident zero for a clearly seen different activity contradicts a
    # positive frame reading even if the timeline's rep estimate is uncertain.
    timeline = views.get("timeline", {})
    if (views[choice]["count"] > 0 and timeline.get("activity") == "other"
            and timeline.get("confidence") == "high" and timeline.get("observations")):
        return {}, "activity_conflict"
    return views[choice], "+".join(eligible_views)


def _motion_vote(motion, visibility):
    """Image motion is an independent measurement; crop context can qualify it."""
    if (visibility.get("status") != "classified" or visibility.get("confidence") not in {"high", "medium"}
            or visibility.get("coverage") not in {"brief_phase_exits", "continuous"}):
        return dict(motion, confidence="low") if motion.get("closeup_events") else motion
    activity = visibility.get("activity_context")
    if activity in {"supported_exercise", "other_visible_activity"} and visibility["coverage"] == "continuous":
        if motion.get("visibility_probe", {}).get("stationary_textured_scene") and not motion.get("end_times_s"):
            return dict(motion, count=0, end_times_s=[], confidence="high", status="counted")
    # Three independently selected spatial masks must see every return; the AI
    # supplies neither this count nor any of its timestamps. A noisy trace or
    # camera motion never becomes a vote on the strength of the context review.
    reasons = set(motion.get("reasons", []))
    count = motion.get("count")
    if (activity == "supported_exercise" and type(count) is int and count >= 3
            and "motion_concentrated_at_edge_or_small_region" in reasons
            and reasons <= {"motion_concentrated_at_edge_or_small_region", "weak_endpoint_match"}
            and motion.get("counts_by_spatial_mask") == [count] * 3
            and len(motion.get("uncertain_end_times_s", [])) <= count * .20):
        return dict(motion, confidence="medium")
    return motion


def allows_border_review(evidence):
    visibility = evidence.get("visibility", {})
    timeline = evidence.get("timeline", {})
    motion = evidence["motion"]
    # A magnified crop observes more anatomy than the small overview tiles.
    # Keep its negative identification when the scout also cannot recognize a press.
    unidentified_crop = (visibility.get("shared_with") == "frames"
                         and visibility.get("activity_context") == "unidentified"
                         and timeline.get("activity") != "pushups")
    return (visibility.get("status") == "classified"
            and not unidentified_crop
            and visibility.get("activity_context") != "other_visible_activity"
            and visibility.get("coverage") != "possible_hidden_reps"
            and not visibility.get("hidden_intervals_s")
            and not motion.get("visibility_probe", {}).get("featureless_intervals_s")
            and "substantial_camera_motion" not in motion.get("reasons", [])
            and not (timeline.get("activity") == "other" and timeline.get("confidence") == "high"))


def border_motion_vote(evidence):
    """Local views of the same crossing supply at most one vote."""
    crossings = evidence.get("border_motion", {})
    silhouette = evidence.get("border_presence", {})
    if crossings.get("hidden_intervals_s") or silhouette.get("extended_absence_intervals_s"):
        return {}
    candidates = []
    for measurement in (crossings, silhouette):
        if measurement.get("observed_cycles", 0):
            candidate = dict(measurement, count=measurement["observed_cycles"], status="counted")
            if eligible(candidate):
                candidates.append(candidate)
    if not candidates or len(candidates) == 2 and not agree(*candidates):
        return {}
    return candidates[0]


def corroborated_border_gaps(evidence):
    """Intersect prolonged silhouette loss with a second image measurement."""
    crossings = evidence.get("border_motion", {}).get("hidden_intervals_s", [])
    silhouette = evidence.get("border_presence", {}).get("extended_absence_intervals_s", [])
    return [{"start_s": max(a, c), "stop_s": min(b, d)}
            for a, b in crossings for c, d in silhouette
            if min(b, d) - max(a, c) >= .5]


def _border_conclusion(evidence):
    frames = evidence.get("border_frames", {})
    if not eligible(frames) or not frames["count"] or not allows_border_review(evidence):
        return None
    motion = border_motion_vote(evidence)
    if not agree(frames, motion):
        return None
    pose = evidence["pose"]
    methods = ["motion", "vision"]
    if agree(pose, frames) and agree(pose, motion):
        methods.insert(0, "pose")
    return {"status": "counted", "count": frames["count"], "estimate": None,
            "end_times_s": frames["end_times_s"], "method": "+".join(methods),
            "quorum": {"required": 2, "total": 3, "votes": {
                "pose": pose["count"] if eligible(pose) else None,
                "motion": motion["count"], "vision": frames["count"]},
                "confirmed_by": methods, "confirmations": len(methods), "vision_basis": "border_frames"},
            "visibility": {"status": "classified", "activity_context": "cropped_exercise",
                           "coverage": "brief_phase_exits", "hidden_intervals_s": [],
                           "observations": frames.get("observations", [])}}


def conclusion(evidence):
    if edge_result := _border_conclusion(evidence):
        return edge_result
    pose, motion = evidence["pose"], evidence["motion"]
    visibility = evidence.get("visibility", {})
    classified = visibility.get("status") == "classified"
    vision, vision_basis = vision_vote(evidence)
    readings = {"pose": pose, "motion": _motion_vote(motion, visibility), "vision": vision}
    usable = {k: v for k, v in readings.items() if eligible(v)}
    votes = {k: usable[k]["count"] if k in usable else None for k in METHODS}
    groups = [pair for pair in combinations(usable, 2) if agree(usable[pair[0]], usable[pair[1]])]
    # Three matching counts are unanimous only when all three event sequences
    # agree pairwise. A midpoint can be close to two incompatible timestamps.
    if len(groups) == 3:
        winners = list(METHODS)
    else:
        winners = list(max(groups, key=lambda pair: ("vision" in pair, "pose" in pair), default=()))
    timeline = evidence.get("timeline", {})
    frames = evidence.get("frames", {})
    activity = timeline.get("activity") if timeline.get("observations") else None
    if winners and usable[winners[0]]["count"] > 0 and activity == "other" and eligible(timeline):
        winners = []
    gaps = visibility.get("hidden_intervals_s", [])
    coverage = visibility.get("coverage")
    context = visibility.get("activity_context")
    if classified and (coverage in {"possible_hidden_reps", "indeterminate"} or context == "unidentified"
                       or winners and context == "other_visible_activity" and usable[winners[0]]["count"] > 0):
        winners = []
    featureless = motion.get("visibility_probe", {}).get("featureless_intervals_s", [])
    # Even offline, an inserted blank section between observable strokes can
    # hide extra reps. It cannot be treated as a measured stationary phase.
    if not classified and featureless:
        winners = []
    quorum = {"required": 2, "total": 3, "votes": votes, "confirmed_by": winners,
              "confirmations": len(winners), "vision_basis": vision_basis}
    if lost := corroborated_border_gaps(evidence):
        crossings = evidence["border_motion"]
        return {"status": "unresolved", "count": None, "estimate": None, "end_times_s": [],
                "observed_motion_cycles": crossings["observed_cycles"], "method": "incomplete_visibility",
                "quorum": dict(quorum, confirmed_by=[], confirmations=0),
                "visibility": {"status": "classified", "activity_context": context or "unidentified",
                               "coverage": "possible_hidden_reps", "hidden_intervals_s": gaps or lost,
                               "observations": visibility.get("observations", [])}}
    if winners:
        source = next(k for k in ("vision", "pose", "motion") if k in winners)
        chosen = usable[source]
        return {"status": "counted", "count": chosen["count"], "estimate": None,
                "end_times_s": chosen["end_times_s"], "method": "+".join(winners), "quorum": quorum}

    # Keep visible motion as an estimate only when there is evidence of a person
    # exercising. An abstaining source never becomes a vote in this calculation.
    observed = [(k, r) for k, r in (("motion", motion), ("pose", pose), ("frames", frames),
                                     ("timeline", timeline)) if r.get("end_times_s")]
    if (classified and (context in {"unidentified", "other_visible_activity"} or coverage == "possible_hidden_reps")
            or featureless and not classified):
        # A visible-cycle tally may help a reader. Extrapolating the total
        # across the blind interval or naming head movements push-ups would
        # attach information to the clip that its pixels do not contain.
        unknown = [(g["start_s"], g["stop_s"]) for g in gaps] if classified else featureless
        visible_counts = {}
        for name, result in observed:
            times = result["end_times_s"]
            starts = ({event["end_s"]: event["start_s"] for event in result.get("events", [])}
                      if name == "motion" else {})
            visible_counts[name] = sum(not any(starts.get(t, t) <= b and t >= a for a, b in unknown)
                                       for t in times)
        return {"status": "unresolved", "count": None, "estimate": None, "end_times_s": [],
                "observed_motion_cycles": visible_counts.get("motion"), "observed_counts": visible_counts,
                "method": "incomplete_visibility", "quorum": quorum}
    exercise_visible = (eligible(pose) or eligible(frames) or activity == "pushups"
                        or (frames.get("observed_cycles", 0) > 0 and frames.get("observations")))
    if observed and exercise_visible and activity != "other":
        def agreement_score(item):
            return sum(event_match(item[1], r)["f1"] for k, r in observed if k != item[0])
        source, best = max(observed, key=agreement_score)
        quorum["support_for_estimate"] = [name for name, result in usable.items()
                                          if result["count"] == len(best["end_times_s"])]
        return {"status": "estimated", "count": None, "estimate": len(best["end_times_s"]),
                "end_times_s": best["end_times_s"], "method": source, "quorum": quorum,
                "observed_counts": {k: len(v["end_times_s"]) for k, v in observed},
                "activity": activity or "uncertain"}
    return {"status": "unresolved", "count": None, "estimate": None, "end_times_s": [],
            "observed_motion_cycles": len(motion.get("end_times_s", [])) or None,
            "method": "insufficient_evidence", "quorum": quorum}
