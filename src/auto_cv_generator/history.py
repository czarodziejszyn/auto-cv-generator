"""Finished runs saved under the output folder (one folder per run, with run.json)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from auto_cv_generator.graph.state import CVState

RUN_FILE = "run.json"


@dataclass
class Run:
    path: Path
    state: CVState

    @property
    def name(self) -> str:
        return self.path.name


class RunNotFound(Exception):
    pass


def list_runs(root: Path) -> list[Run]:
    """Newest first. Folders without a readable run.json are skipped."""
    runs = []
    for file in root.glob(f"*/{RUN_FILE}"):
        try:
            state = CVState.model_validate_json(file.read_text(encoding="utf-8"))
        except (ValidationError, ValueError, OSError):
            continue
        runs.append(Run(path=file.parent, state=state))

    # finished_at is recorded at render time; folder mtime is a fallback for older runs.
    def key(run: Run) -> float:
        if run.state.finished_at:
            return run.state.finished_at.timestamp()
        return run.path.stat().st_mtime

    return sorted(runs, key=key, reverse=True)


def find_run(root: Path, ref: str | None) -> Run:
    """`ref`: None/"latest", a 1-based index from `cv list`, or (part of) a folder name."""
    runs = list_runs(root)
    if not runs:
        raise RunNotFound(f"No runs in {root}/ yet — create one with `cv generate`.")
    if ref in (None, "latest"):
        return runs[0]
    if ref.isdigit():
        i = int(ref)
        if 1 <= i <= len(runs):
            return runs[i - 1]
        raise RunNotFound(f"There are {len(runs)} runs; use 1-{len(runs)} (see `cv list`).")
    matches = [r for r in runs if r.name == ref] or [r for r in runs if ref in r.name]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RunNotFound(f"No run named '{ref}' in {root}/ (see `cv list`).")
    names = ", ".join(r.name for r in matches)
    raise RunNotFound(f"'{ref}' is ambiguous: {names}")
