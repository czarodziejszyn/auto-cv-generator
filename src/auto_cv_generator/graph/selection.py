"""Choose which projects go on the CV — deterministic, given the LLM's requirement matches.

Greedy weighted set cover:
  * Every requirement has a weight (must-have 2, nice-to-have 1) and every piece of evidence
    a credit (strong 1, partial 0.5). A requirement's coverage is its best credit among the
    entries shown on the CV.
  * Experience, skills and profile are always shown, so they form the baseline.
  * Phase 1 fills up to `target` projects, ranked by coverage gain plus a "showcase" term:
    how much of the offer the project proves on its own (`proof`), scaled by SHOWCASE_WEIGHT.
    Without it, a strong project whose skills are already covered by a job would be dropped
    for a weak one that covers one leftover requirement. Retrieval relevance breaks ties.
  * Phase 2 keeps adding projects up to `maximum` while a project still closes a meaningful
    gap (gain >= `min_gain`, i.e. at least a must-have at partial or a nice-to-have at strong).
    Covering every requirement beats sticking to an arbitrary project count.
"""

from __future__ import annotations

from .schemas import Importance, ProjectPick, RequirementMatch

WEIGHT = {Importance.MUST_HAVE: 2.0, Importance.NICE_TO_HAVE: 1.0}
CREDIT = {"strong": 1.0, "partial": 0.5}
SHOWCASE_WEIGHT = 0.25


def credit(match: RequirementMatch, shown: set[str]) -> float:
    return max((CREDIT[e.strength] for e in match.evidence if e.entry_id in shown), default=0.0)


def gain(matches: list[RequirementMatch], shown: set[str], project_id: str) -> float:
    with_project = shown | {project_id}
    return sum(
        WEIGHT[m.requirement.importance] * (credit(m, with_project) - credit(m, shown))
        for m in matches
    )


def proof(matches: list[RequirementMatch], project_id: str) -> float:
    """Weighted evidence the project provides on its own, ignoring what is already covered."""
    return sum(WEIGHT[m.requirement.importance] * credit(m, {project_id}) for m in matches)


def covers(matches: list[RequirementMatch], project_id: str) -> list[str]:
    return [
        m.requirement.name for m in matches if any(e.entry_id == project_id for e in m.evidence)
    ]


def coverage_ratio(matches: list[RequirementMatch], shown: set[str]) -> float:
    """Weighted share of requirements covered by the entries shown (0..1)."""
    total = sum(WEIGHT[m.requirement.importance] for m in matches)
    if not total:
        return 0.0
    return sum(WEIGHT[m.requirement.importance] * credit(m, shown) for m in matches) / total


def make_pick(
    matches: list[RequirementMatch],
    relevance: dict[str, float],
    project_id: str,
    for_coverage: bool = False,
) -> ProjectPick:
    return ProjectPick(
        project_id=project_id,
        relevance=relevance.get(project_id, 0.0),
        covers=covers(matches, project_id),
        for_coverage=for_coverage,
    )


def select_projects(
    matches: list[RequirementMatch],
    relevance: dict[str, float],
    baseline: set[str],
    target: int = 4,
    maximum: int = 6,
    min_gain: float = 1.0,
) -> list[ProjectPick]:
    """`relevance` maps every candidate project ID to its retrieval score."""
    pool = sorted(relevance)  # sorted → deterministic tie-breaking
    shown = set(baseline)
    picks: list[ProjectPick] = []

    while pool and len(picks) < maximum:
        filling = len(picks) < target
        if filling:
            best = max(
                pool,
                key=lambda p: (
                    gain(matches, shown, p) + SHOWCASE_WEIGHT * proof(matches, p),
                    relevance[p],
                ),
            )
        else:
            best = max(pool, key=lambda p: (gain(matches, shown, p), relevance[p]))
        best_gain = gain(matches, shown, best)
        if filling and best_gain == 0 and proof(matches, best) == 0 and relevance[best] == 0:
            break  # nothing relevant left to fill with
        if not filling and best_gain < min_gain:
            break
        picks.append(make_pick(matches, relevance, best, for_coverage=not filling))
        shown.add(best)
        pool.remove(best)
    return picks
