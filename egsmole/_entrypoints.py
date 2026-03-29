from __future__ import annotations

import runpy
import sys
from pathlib import Path


def _repo_root() -> Path:
    # In-source tree: <repo>/egsmole/_entrypoints.py
    return Path(__file__).resolve().parents[1]


def _locate_distribution_file(relative_path: str) -> Path | None:
    try:
        import importlib.metadata as md

        dist = md.distribution("egsmole")
        candidate = Path(dist.locate_file(relative_path))
        return candidate if candidate.exists() else None
    except Exception:
        return None


def _locate(relative_path: str) -> Path:
    installed = _locate_distribution_file(relative_path)
    if installed is not None:
        return installed

    # Development/source-tree fallback: allow callers to reference the installed
    # data-files layout even when running from a git checkout.
    if relative_path.startswith("egsmole/scripts/"):
        alt = "scripts/" + relative_path.removeprefix("egsmole/scripts/")
        candidate = _repo_root() / alt
        if candidate.exists():
            return candidate

    candidate = _repo_root() / relative_path
    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        f"Could not locate {relative_path!r} in the installed distribution or repo checkout."
    )


def _run_script(relative_path: str) -> None:
    script_path = _locate(relative_path)
    runpy.run_path(str(script_path), run_name="__main__")


def train() -> None:
    _run_script("egsmole/scripts/train.py")


def dataprep() -> None:
    _run_script("egsmole/scripts/dataprep.py")


def eval() -> None:
    # The legacy eval script defaults --save_dir relative to its own location.
    # In some installs that directory may be read-only; default to CWD unless the
    # user explicitly provides --save_dir.
    if not any(arg == "--save_dir" or arg.startswith("--save_dir=") for arg in sys.argv[1:]):
        sys.argv.append("--save_dir=.")

    _run_script("egsmole/scripts/eval.py")
