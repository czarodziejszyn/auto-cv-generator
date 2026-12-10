from datetime import datetime
from pathlib import Path

import pytest

from auto_cv_generator.graph.schemas import OfferAnalysis
from auto_cv_generator.graph.state import CVState
from auto_cv_generator.history import RunNotFound, find_run, list_runs


def _run(root: Path, name: str, minute: int | None) -> None:
    state = CVState(
        offer_text="x",
        analysis=OfferAnalysis(
            role="Dev", seniority="mid", language="en", requirements=[], keywords=[]
        ),
        finished_at=datetime(2026, 1, 1, 12, minute) if minute is not None else None,
    )
    (root / name).mkdir()
    (root / name / "run.json").write_text(state.model_dump_json())


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _run(tmp_path, "2026-01-01_acme", 1)
    _run(tmp_path, "2026-01-01_acme-2", 5)
    _run(tmp_path, "2026-01-01_globex", 3)
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "run.json").write_text("{not json")
    return tmp_path


def test_list_runs_newest_first_and_skips_broken(root: Path):
    assert [r.name for r in list_runs(root)] == [
        "2026-01-01_acme-2",
        "2026-01-01_globex",
        "2026-01-01_acme",
    ]


def test_find_run_by_latest_index_and_name(root: Path):
    assert find_run(root, None).name == "2026-01-01_acme-2"
    assert find_run(root, "3").name == "2026-01-01_acme"
    assert find_run(root, "globex").name == "2026-01-01_globex"
    assert find_run(root, "2026-01-01_acme").name == "2026-01-01_acme"  # exact beats substring


@pytest.mark.parametrize(
    "ref, message", [("initech", "No run"), ("01_", "ambiguous"), ("9", "1-3")]
)
def test_find_run_errors(root: Path, ref: str, message: str):
    with pytest.raises(RunNotFound, match=message):
        find_run(root, ref)


def test_empty_output(tmp_path: Path):
    assert list_runs(tmp_path / "missing") == []
    with pytest.raises(RunNotFound, match="cv generate"):
        find_run(tmp_path / "missing", None)
