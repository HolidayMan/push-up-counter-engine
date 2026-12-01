"""Private on-disk cache for expensive image evaluations."""
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)


def judge_cached(path, digest, backend, model, directory, *, refresh=False, fps=6, instructions=None, strategy='frames', motion=None):
    src = Path(__file__).parent
    if strategy == "timeline":
        descriptor = [digest, backend, model, strategy, file_hash(src / "timeline_judge.py")]
    elif strategy == "visibility":
        descriptor = [digest, backend, model, strategy, file_hash(src / "visibility.py"),
                      file_hash(src / "timeline_judge.py")]
    elif strategy == "crop":
        descriptor = [digest, backend, model, strategy, file_hash(src / "crop_judge.py"),
                      file_hash(src / "visibility.py"), file_hash(src / "vision_judge.py")]
    elif strategy == "form":
        descriptor = [digest, backend, model, strategy, file_hash(src / "form_judge.py"), motion or {}]
    elif strategy == "frames":
        descriptor = [digest, backend, model, fps, instructions, file_hash(src / "vision_judge.py")]
    else:
        raise ValueError(f"Unknown visual strategy: {strategy}")
    if backend == "codex":
        descriptor.append(file_hash(src / "codex_transport.py"))
    key = hashlib.sha256(json.dumps(descriptor).encode()).hexdigest()
    cached = directory / (key + ".json")
    directory.mkdir(parents=True, exist_ok=True)
    with cached.with_suffix(".lock").open("a") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX)
        return _locked_judge(cached, path, backend, model, strategy, refresh, fps, instructions, motion)


def _locked_judge(cached, path, backend, model, strategy, refresh, fps, instructions, motion):
    from .codex_transport import codex_transport
    from .vision_judge import judge_video

    if not refresh and cached.is_file():
        try:
            result = json.loads(cached.read_text())
            return dict(result, cached=True)
        except (OSError, ValueError):
            pass
    transport = codex_transport if backend == "codex" else None
    if strategy == "timeline":
        from .timeline_judge import judge_timeline
        result = judge_timeline(path, model=model, timeout_s=360, transport=transport)
    elif strategy == "visibility":
        from .visibility import judge_visibility
        result = judge_visibility(path, model=model, timeout_s=360, transport=transport)
    elif strategy == "crop":
        from .crop_judge import judge_crop
        result = judge_crop(path, model=model, timeout_s=360, transport=transport)
    elif strategy == "form":
        from .form_judge import judge_form
        result = judge_form(path, motion or {}, model=model, timeout_s=360, transport=transport)
    else:
        result = judge_video(path, model=model, fps=fps, instructions=instructions,
                             timeout_s=360, transport=transport)
    if backend == "codex":
        result["estimated_standard_usd"] = None
    result["backend"] = backend
    result["cached"] = False
    # Cache substantive visual judgments, including honest ambiguity. Transport
    # errors, refusals and partial (interrupted) runs must be retried.
    visual_only = {"ambiguous_exercise_form", "ambiguous_visual_evidence", "ambiguous_timeline_evidence",
                   "unidentified_periodic_motion", "unobservable_interval", "other_activity"}
    if result["status"] in {"counted", "classified"} or (result.get("observations") and set(result["reasons"]) <= visual_only):
        write_json(cached, result)
    return result
