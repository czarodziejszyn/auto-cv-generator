import pytest

from auto_cv_generator.graph.schemas import (
    Evidence,
    Importance,
    MatchStatus,
    Requirement,
    RequirementCategory,
    RequirementMatch,
)
from auto_cv_generator.graph.selection import coverage_ratio, gain, select_projects

MUST, NICE = Importance.MUST_HAVE, Importance.NICE_TO_HAVE


def match(name: str, importance: Importance, **evidence: str) -> RequirementMatch:
    """match("Python", MUST, p1="strong", p2="partial")"""
    req = Requirement(name=name, importance=importance, category=RequirementCategory.TECHNOLOGY)
    return RequirementMatch(
        requirement=req,
        evidence=[Evidence(entry_id=k, strength=v, why="-") for k, v in evidence.items()],
    )


def ids(picks):
    return [p.project_id for p in picks]


def test_status_derived_from_evidence():
    assert match("X", MUST, a="partial", b="strong").status is MatchStatus.STRONG
    assert match("X", MUST, a="partial").status is MatchStatus.PARTIAL
    assert match("X", MUST).status is MatchStatus.MISSING
    assert match("X", MUST, a="strong").status_within({"b"}) is MatchStatus.MISSING


def test_gain_counts_only_improvement_and_weights():
    m = [match("A", MUST, p1="partial", p2="strong"), match("B", NICE, p2="strong")]
    assert gain(m, set(), "p1") == pytest.approx(1.0)  # 2 * 0.5
    assert gain(m, {"p1"}, "p2") == pytest.approx(2 * 0.5 + 1 * 1.0)


def test_greedy_prefers_coverage_over_relevance():
    m = [match("A", MUST, p1="strong"), match("B", MUST, p2="strong")]
    # p3 is the most "similar" but proves nothing
    picks = select_projects(m, {"p1": 0.6, "p2": 0.5, "p3": 0.9}, set(), target=2)
    assert ids(picks) == ["p1", "p2"]


def test_fills_to_target_by_relevance_when_requirements_are_covered():
    m = [match("A", MUST, p1="strong")]
    picks = select_projects(m, {"p1": 0.5, "p2": 0.8, "p3": 0.7, "p4": 0.0}, set(), target=3)
    assert ids(picks) == ["p1", "p2", "p3"]  # p4 irrelevant: not used as filler
    assert not any(p.for_coverage for p in picks)


def test_exceeds_target_to_cover_must_have_gaps():
    m = [
        match("A", MUST, p1="strong"),
        match("B", MUST, p2="strong"),
        match("C", MUST, p3="partial"),  # only p3 covers C, and only partially
        match("D", NICE, p4="partial"),  # gain 0.5 < min_gain: not worth an extra project
    ]
    rel = {"p1": 0.9, "p2": 0.9, "p3": 0.1, "p4": 0.1, "p5": 0.95}
    picks = select_projects(m, rel, set(), target=2, maximum=6)
    assert ids(picks) == ["p1", "p2", "p3"]
    assert picks[2].for_coverage and picks[2].covers == ["C"]


def test_showcase_keeps_strong_project_whose_skills_a_job_already_covers():
    m = [
        match("Python", MUST, job="strong", big="strong"),
        match("PostgreSQL", MUST, job="strong", big="strong"),
        match("Docker", MUST, job="strong", big="strong"),
        match("Code review", MUST, small="partial"),
    ]
    rel = {"big": 0.6, "small": 0.6}
    # big: gain 0 + 0.25 * 6 = 1.5 beats small: gain 1 + 0.25 * 1 = 1.25
    picks = select_projects(m, rel, {"job"}, target=1)
    # ...and small is still added afterwards because it closes a must-have gap
    assert [(p.project_id, p.for_coverage) for p in picks] == [("big", False), ("small", True)]


def test_respects_maximum():
    m = [match(f"R{i}", MUST, **{f"p{i}": "strong"}) for i in range(10)]
    picks = select_projects(m, {f"p{i}": 0.5 for i in range(10)}, set(), target=2, maximum=4)
    assert len(picks) == 4


def test_baseline_counts_as_covered():
    m = [match("Kafka", MUST, job="strong", p1="strong"), match("Go", MUST, p2="strong")]
    picks = select_projects(m, {"p1": 0.9, "p2": 0.5}, {"job"}, target=1)
    assert ids(picks) == ["p2"]


def test_coverage_ratio():
    m = [match("A", MUST, p1="strong"), match("B", NICE, p1="partial")]
    assert coverage_ratio(m, {"p1"}) == pytest.approx((2 + 0.5) / 3)
    assert coverage_ratio([], {"p1"}) == 0.0
