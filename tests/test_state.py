import pytest
from pydantic import ValidationError

from auto_cv_generator.graph import CVState
from auto_cv_generator.graph.schemas import (
    Critique,
    Importance,
    MatchStatus,
    Requirement,
    RequirementCategory,
    RequirementMatch,
)


def _match(name: str, importance: Importance, status: MatchStatus) -> RequirementMatch:
    req = Requirement(name=name, importance=importance, category=RequirementCategory.TECHNOLOGY)
    return RequirementMatch(requirement=req, status=status)


def test_initial_state():
    state = CVState(offer_text="Python dev")
    assert state.iteration == 0
    assert state.gaps == []
    assert state.match_score == 0.0


def test_gaps_and_match_score():
    state = CVState(
        offer_text="x",
        matches=[
            _match("Python", Importance.MUST_HAVE, MatchStatus.STRONG),  # 2 / 2
            _match("AWS", Importance.MUST_HAVE, MatchStatus.MISSING),  # 0 / 2
            _match("FastAPI", Importance.NICE_TO_HAVE, MatchStatus.PARTIAL),  # 0.5 / 1
        ],
    )
    assert [g.requirement.name for g in state.gaps] == ["AWS", "FastAPI"]
    assert state.match_score == pytest.approx(2.5 / 5)


def test_state_json_roundtrip():
    match = _match("Go", Importance.MUST_HAVE, MatchStatus.STRONG)
    state = CVState(offer_text="x", matches=[match])
    assert CVState.model_validate_json(state.model_dump_json()) == state


def test_critique_score_bounds():
    with pytest.raises(ValidationError):
        Critique(score=11, issues=[])
