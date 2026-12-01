"""Count push-ups in every video in a directory and persist the evidence for each decision."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .count_pushups import count as count_pose
from .judge_cache import file_hash, judge_cached, write_json
from .motion import propose_motion
from .report import write_summary
from .votes import agree, allows_border_review, border_motion_vote, conclusion, corroborated_border_gaps, event_match
from .sampling import exercise_profile, sampling_plan
from .visibility import EDGE_FRAME_INSTRUCTIONS, needs_visibility_review
from .border_review import BORDER_INSTRUCTIONS, BOUNDARY_INSTRUCTIONS
from .border_motion import measure_border_video
from .border_presence import scan_border_presence

MEDIA = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".ogv", ".3gp", ".mts"}
MODELS = {"api": "gpt-6.2-astra", "codex": "gpt-6.1-sol"}


def discover(folder: Path) -> list[Path]:
    if folder.is_file():
        return [folder]
    if not folder.is_dir():
        raise ValueError(f"Input does not exist: {folder}")
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in MEDIA and p.is_file() and not p.is_symlink())


def resolve_backend(choice: str) -> str:
    if choice != "auto":
        return choice
    if os.getenv("OPENAI_API_KEY"):
        return "api"
    if shutil.which("codex"):
        try:
            if subprocess.run(["codex", "login", "status"], capture_output=True, timeout=10).returncode == 0:
                return "codex"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "offline"


def probe(path):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "format=duration:stream=width,height,duration", "-of", "json", str(path.resolve())
    ], stderr=subprocess.DEVNULL, timeout=30)
    info = json.loads(raw)
    stream = info["streams"][0]
    duration = stream.get("duration") or info.get("format", {}).get("duration")
    return {"width": stream["width"], "height": stream["height"],
            "duration_s": round(float(duration), 3) if duration and duration != "N/A" else None}


def observe_border(path):
    results = {}
    for name, measure in (("border_motion", measure_border_video), ("border_presence", scan_border_presence)):
        try:
            results[name] = measure(path)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as err:
            results[name] = {"status": "error", "reasons": [f"{name}_failed:{type(err).__name__}"]}
    return results


def analyze(path: Path, folder: Path, backend: str, model: str, directory: Path, audit: bool, refresh: bool):
    started = time.monotonic()
    key = path.name if folder.is_file() else str(path.relative_to(folder))
    record = {"file": key}
    try:
        record["sha256"] = file_hash(path)
        record.update(probe(path))
    except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as err:
        return dict(record, status="error", count=None, estimate=None,
                    reason=f"unreadable_video:{type(err).__name__}")
    evidence = {}
    for name, method in (("pose", count_pose), ("motion", propose_motion)):
        try:
            evidence[name] = method(path)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as err:
            evidence[name] = {"count": None, "end_times_s": [], "status": "error",
                              "reasons": [f"{name}_failed:{type(err).__name__}"]}
    if backend != "offline":
        def read(strategy, **options):
            try:
                return judge_cached(path, record["sha256"], backend, model, directory,
                                    strategy=strategy, refresh=refresh, **options)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as err:
                return {"count": None, "end_times_s": [], "status": "error",
                        "reasons": [f"judge_failed:{type(err).__name__}"]}

        # This first compact pass covers the whole clip and identifies its
        # tempo and movements without passing a proposed count to the next pass.
        evidence["timeline"] = read("timeline")
        timeline = evidence["timeline"]
        check_visibility = needs_visibility_review(evidence["pose"], evidence["motion"], timeline)
        narrow = evidence["motion"].get("visibility_probe", {}).get("narrow_aperture")
        if narrow:
            crop = read("crop")
            if crop.get("visibility"):
                evidence["frames"] = crop
                evidence["visibility"] = dict(crop["visibility"], shared_with="frames")
                record["frame_sampling"] = {"fps": crop["fps"], "reason": "unmatted_view"}
            else:
                evidence["crop_attempt"] = crop
        if check_visibility:
            quiet = evidence["motion"].get("visibility_probe", {}).get("quiet_intervals_s")
            if quiet and evidence["pose"].get("visible_fraction", 1) < .55 and "visibility" not in evidence:
                evidence.update(observe_border(path))
                if gaps := corroborated_border_gaps(evidence):
                    evidence["visibility"] = {
                        "status": "classified", "activity_context": "unidentified",
                        "coverage": "possible_hidden_reps", "hidden_intervals_s": gaps,
                        "observations": ["Both image measurements lose the foreground contour at the edge."],
                        "shared_with": "border_motion"}
            if "visibility" not in evidence:
                evidence["visibility"] = read("visibility")
            record["visibility"] = {key: evidence["visibility"].get(key) for key in
                                    ("status", "activity_context", "coverage", "hidden_intervals_s", "observations")}
        first = conclusion(evidence)
        if first["count"] is None and allows_border_review(evidence):
            if "border_motion" not in evidence:
                evidence.update(observe_border(path))
            local = border_motion_vote(evidence)
            if local:
                fps = max(8, sampling_plan(timeline, evidence["motion"])["fps"])
                evidence["border_frames"] = read("frames", fps=fps, instructions=BORDER_INSTRUCTIONS)
                # When a cropped start or finish is disputed, inspect both
                # boundaries once at higher resolution in time. Keep both readings.
                visual = evidence["border_frames"]
                if (evidence["border_motion"].get("partial_boundaries") and visual.get("observations")
                        and not agree(visual, local)):
                    evidence["border_frames_initial"] = visual
                    fps = max(12, fps + 2)
                    evidence["border_frames"] = read("frames", fps=fps, instructions=BOUNDARY_INSTRUCTIONS)
                first = conclusion(evidence)
        # Inspect the limbs at representative upper/lower phases when wide
        # overview frames alone cannot rule out a compound movement.
        needs_detail = (timeline.get("exercise_variant") in {"standard", "rotation", "spiderman", "mixed", "unclear"}
                        or timeline.get("variant_confidence") != "high"
                        or bool(evidence["motion"].get("alternating_region")) or check_visibility)
        border_confirmed = first.get("quorum", {}).get("vision_basis") == "border_frames"
        if border_confirmed:
            record["frame_sampling"] = {"fps": fps, "reason": "border_returns"}
        inspect_form = audit or (needs_detail and not border_confirmed)
        if inspect_form:
            evidence["form"] = read("form", motion=evidence["motion"])
        if "frames" not in evidence and (inspect_form or first["count"] is None):
            profile = exercise_profile(timeline, form=evidence.get("form"), motion=evidence["motion"])
            plan = sampling_plan(profile, evidence["motion"])
            extra = " " + EDGE_FRAME_INSTRUCTIONS if check_visibility else ""
            frames = read("frames", fps=plan["fps"], instructions=plan["instructions"] + extra)
            evidence["frames"] = frames
            detailed_profile = exercise_profile(timeline, frames, evidence.get("form"), evidence["motion"])
            revised = sampling_plan(detailed_profile, evidence["motion"])
            if revised["fps"] > plan["fps"]:
                # Preserve the first pass for audit. Only the denser reading
                # is eligible to represent the frame method in the final vote.
                evidence["frames_initial"] = frames
                plan = revised
                evidence["frames"] = read("frames", fps=plan["fps"], instructions=plan["instructions"] + extra)
            record["frame_sampling"] = {key: value for key, value in plan.items() if key != "instructions"}
    record.update(exercise_profile(evidence.get("timeline", {}), evidence.get("frames") or evidence.get("border_frames"),
                                   evidence.get("form"), evidence["motion"]))
    record.update(conclusion(evidence))
    technical = {}
    visual_reasons = {"ambiguous_exercise_form", "ambiguous_visual_evidence", "unobservable_interval",
                      "unidentified_periodic_motion", "other_activity"}
    for kind, reading in evidence.items():
        reasons = reading.get("reasons", [])
        if kind in {"form", "frames_initial", "frames", "timeline", "visibility", "crop_attempt",
                    "border_frames", "border_frames_initial"}:
            reasons = [reason for reason in reasons if reason not in visual_reasons]
        elif reading.get("status") != "error":
            reasons = []
        if reasons:
            technical[kind] = reasons
    if technical:
        record["technical_errors"] = technical
        if record["status"] == "unresolved" and not any(
                evidence.get(k, {}).get("observations") for k in ("frames", "timeline")):
            record["status"] = "error"
    if backend == "offline":
        record["vision_skipped"] = "offline"
    record["evidence"] = evidence
    record["elapsed_s"] = round(time.monotonic() - started, 2)
    return record


def summarize(videos):
    statuses = {k: sum(row["status"] == k for row in videos)
                for k in ("counted", "estimated", "unresolved", "error")}
    judges = [result for row in videos for name, result in row.get("evidence", {}).items()
              if name in {"form", "frames_initial", "frames", "timeline", "visibility", "crop_attempt",
                          "border_frames", "border_frames_initial"}
              and not result.get("shared_with")]
    fresh = [judge for judge in judges if not judge.get("cached")]
    return {**statuses, "confirmed_reps": sum(row.get("count") or 0 for row in videos),
            "clips_with_ai": sum(any(k in row.get("evidence", {}) for k in ("frames", "timeline")) for row in videos),
            "judge_cache_hits": len(judges) - len(fresh),
            "new_requests": sum(j.get("requests", 0) for j in fresh),
            "new_reported_tokens": {key: sum(j.get("usage", {}).get(key, 0) for j in fresh)
                                    for key in ("input_tokens", "output_tokens")}}


def run(folder, output, backend="auto", model=None, audit=False, refresh=False, jobs=1):
    folder, output = Path(folder), Path(output)
    if output.suffix.lower() != ".json":
        raise ValueError("The report filename must end in .json")
    backend = resolve_backend(backend)
    model = model or MODELS.get(backend)
    metadata = {"backend": backend, "model": model, "audit_all": audit,
                "input": str(folder.resolve()), "started_utc": datetime.now(timezone.utc).isoformat()}
    files = discover(folder)
    if not files:
        raise ValueError("No video files found")
    results = {}
    previous_stat = {}
    def signature(path):
        stat = path.stat()
        return (stat.st_size, stat.st_mtime_ns)
    def process(p):
        return analyze(p, folder, backend, model, output.parent / "judges", audit, refresh)
    # Pick up new clips copied into the directory while this batch was running.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending := [p for p in files if previous_stat.get(p) != signature(p)]:
            previous_stat.update({p: signature(p) for p in pending})
            for path, result in zip(pending, pool.map(process, pending)):
                results[path] = result
                print(f"{result['file']}: {result['status']} {result.get('count') if result.get('count') is not None else result.get('estimate')}", flush=True)
            files = discover(folder)
    report = dict(metadata, completed_utc=datetime.now(timezone.utc).isoformat(),
                  videos=[results[p] for p in files])
    report["summary"] = summarize(report["videos"])
    write_json(output, report)
    write_summary(output.with_suffix(".md"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Video file or directory of videos")
    parser.add_argument("--out", type=Path, default=Path(".runs/latest.json"))
    parser.add_argument("--backend", choices=("auto", "api", "codex", "offline"), default="auto")
    parser.add_argument("--model")
    parser.add_argument("--audit", action="store_true", help="Inspect form and count sequential frames for every clip")
    parser.add_argument("--refresh-judges", action="store_true")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    try:
        report = run(args.input, args.out, args.backend, args.model, args.audit, args.refresh_judges, args.jobs)
    except (OSError, ValueError) as err:
        parser.exit(2, str(err) + "\n")
    return int(any(r["status"] == "error" or r.get("technical_errors") for r in report["videos"]))


if __name__ == "__main__":
    sys.exit(main())
