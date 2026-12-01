"""Public Python interface for counting a set from one video file."""
from pathlib import Path


def count_video(path, *, backend="offline", model=None, cache_dir=".runs/judges", audit=False):
    """Return one analysis record. Use count when status is 'counted'.

    The offline backend processes the video locally. Select 'api' or 'codex'
    to enable visual review. The cache directory holds private judge results.
    """
    from .pipeline import MODELS, analyze, resolve_backend

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Expected a video file: {path}")
    if backend not in {"offline", "api", "codex", "auto"}:
        raise ValueError(f"Unknown backend: {backend}")
    backend = resolve_backend(backend)
    return analyze(path, path, backend, model or MODELS.get(backend), Path(cache_dir), audit, False)
