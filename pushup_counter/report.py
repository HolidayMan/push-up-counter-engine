"""Readable companion to a batch's private JSON evidence."""
import os
import tempfile


VARIANTS = {
    "standard": "standard", "rotation": "rotation", "single_leg": "single-leg",
    "spiderman": "knee to elbow", "incline": "hands elevated", "decline": "feet elevated",
    "narrow": "narrow grip", "wide": "wide grip", "mixed": "mixed set",
    "other": "other movement", "unclear": "unclear variant",
}
VISIBILITY_LABELS = {
    "cropped_exercise": "head or torso returns to view",
    "supported_exercise": "body support visible", "other_visible_activity": "other activity visible",
    "unidentified": "activity unclear", "continuous": "movement continuously visible",
    "brief_phase_exits": "brief exit during one phase", "possible_hidden_reps": "gap may hide reps",
    "indeterminate": "activity during gap unclear",
}


def write_summary(path, report):
    s = report["summary"]
    lines = ["# Push-up count", "",
             f"Videos processed: {len(report['videos'])}. Confirmed reps: {s['confirmed_reps']}.",
             "", "| File | Variant | Result | Votes | Pose | Motion | AI | Frames/s¹ |",
             "|---|---|---:|:---:|---:|---:|---:|---:|"]
    for row in report["videos"]:
        name = row["file"].replace("|", "&#124;").replace("\n", " ")
        if row.get("count") is not None:
            decision = str(row["count"])
        elif row.get("estimate") is not None:
            decision = f"≈{row['estimate']}"
        else:
            decision = "processing error" if row["status"] == "error" else "insufficient evidence"
        q = row.get("quorum", {})
        votes = q.get("votes", {})
        n = q.get("confirmations", 0) or len(q.get("support_for_estimate", []))
        columns = [name, VARIANTS.get(row.get("exercise_variant"), "unclear variant"), decision, f"{n}/3"]
        columns.extend(str(votes[k]) if votes.get(k) is not None else "—" for k in ("pose", "motion", "vision"))
        columns.append(str(row.get("frame_sampling", {}).get("fps", "—")))
        lines.append("| " + " | ".join(columns) + " |")
    lines += ["", "A confirmed count requires two methods to agree on the total and the time of each rep. "
              "A dash means the method did not return a reliable count. Values marked ≈ are estimates "
              "and are excluded from the confirmed total.", "",
              "¹ Sampling rate for the detailed frame review. The initial visual review uses vertical slices "
              "sampled at 16 frames per second. A separate review of exercise phases helps identify the variant.", "",
              f"Clips reviewed by AI: {s['clips_with_ai']}. New requests: {s['new_requests']}. "
              f"Cached reviews used: {s['judge_cache_hits']}.", "",
              f"The [JSON report]({path.with_suffix('.json').name}) includes timestamps for confirmed reps, "
              "individual votes, and the evidence for each decision.", ""]
    if any(row.get("technical_errors") or row["status"] == "error" for row in report["videos"]):
        lines += ["Some videos had processing errors. See the JSON report for details.", ""]
    cropped = [row for row in report["videos"] if row.get("count") is None
               and row.get("visibility", {}).get("status") == "classified"]
    if cropped:
        lines += ["## Visible movement in clips without a confirmed count", "",
                  "| File | Visibility | Visible motion cycles |", "|---|---|---:|"]
        for row in cropped:
            vis = row["visibility"]
            detail = ", ".join(VISIBILITY_LABELS[v] for v in (vis.get("activity_context"), vis.get("coverage"))
                               if v in VISIBILITY_LABELS)
            name = row["file"].replace("|", "&#124;").replace("\n", " ")
            cycles = row.get("observed_motion_cycles")
            lines.append(f"| {name} | {detail} | {cycles if cycles is not None else '—'} |")
        lines += ["", "This table shows observed movement at the frame edge. Only confirmed reps contribute to the total.", ""]
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write("\n".join(lines))
    os.replace(f.name, path)
