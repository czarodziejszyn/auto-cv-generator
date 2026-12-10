import pytest
from pydantic import ValidationError

from auto_cv_generator.graph import CVState
from auto_cv_generator.graph.schemas import (
    Critique,
    Evidence,
    Importance,
    ProjectPick,
    Requirement,
    RequirementCategory,
    RequirementMatch,
)
from auto_cv_generator.library import Experience, Library, Profile
from auto_cv_generator.library.models import Contact


def _match(name: str, importance: Importance, **evidence: str) -> RequirementMatch:
    req = Requirement(name=name, importance=importance, category=RequirementCategory.TECHNOLOGY)
    ev = [Evidence(entry_id=k, strength=v, why="-") for k, v in evidence.items()]
    return RequirementMatch(requirement=req, evidence=ev)


LIB = Library(
    profile=Profile(name="T", contact=Contact(email="t@example.com")),
    projects=[],
    experience=[Experience(id="job", company="C", position="P", description="d")],
)


def test_initial_state():
    state = CVState(offer_text="Python dev")
    assert state.gaps == []
    assert state.library_fit == 0.0


def test_gaps_and_fit():
    state = CVState(
        offer_text="x",
        matches=[
            _match("Python", Importance.MUST_HAVE, job="strong"),
            _match("AWS", Importance.MUST_HAVE),
            _match("FastAPI", Importance.NICE_TO_HAVE, p1="partial"),
        ],
    )
    assert [g.requirement.name for g in state.gaps] == ["AWS", "FastAPI"]
    assert state.library_fit == pytest.approx((2 + 0 + 0.5) / 5)
    assert state.cv_fit(LIB) == pytest.approx(2 / 5)  # p1 not selected, job always shown

    state.selected = [ProjectPick(project_id="p1", relevance=0.5, covers=["FastAPI"])]
    assert state.cv_fit(LIB) == pytest.approx(2.5 / 5)


def test_state_json_roundtrip():
    state = CVState(offer_text="x", matches=[_match("Go", Importance.MUST_HAVE, p="strong")])
    assert CVState.model_validate_json(state.model_dump_json()) == state


def test_critique_score_bounds():
    with pytest.raises(ValidationError):
        Critique(score=11, issues=[])
