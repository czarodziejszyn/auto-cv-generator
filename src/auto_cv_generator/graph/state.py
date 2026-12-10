"""LangGraph state and runtime context.

State holds what changes during a run; the context holds dependencies that stay fixed
for the run (the library, settings). Keeping the library out of the state keeps
checkpoints small and the state focused on decisions the graph made.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from auto_cv_generator.library import Library

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from .schemas import (
    Critique,
    CVDraft,
    MatchStatus,
    OfferAnalysis,
    ProjectPick,
    RequirementMatch,
)


class CVState(BaseModel):
    # input
    offer_text: str

    # parse_offer
    analysis: OfferAnalysis | None = None
    # retrieve
    candidate_ids: list[str] = []
    # select_projects (+ human approval)
    selected: list[ProjectPick] = []
    # match_requirements
    matches: list[RequirementMatch] = []
    # write_cv / critic loop
    draft: CVDraft | None = None
    critique: Critique | None = None
    iteration: int = 0
    # render
    output_dir: Path | None = None

    @property
    def gaps(self) -> list[RequirementMatch]:
        return [m for m in self.matches if m.status is not MatchStatus.STRONG]

    @property
    def match_score(self) -> float:
        """Share of requirements covered; must-haves weigh double, partial counts half."""
        if not self.matches:
            return 0.0
        weight = {"must_have": 2.0, "nice_to_have": 1.0}
        credit = {MatchStatus.STRONG: 1.0, MatchStatus.PARTIAL: 0.5, MatchStatus.MISSING: 0.0}
        total = sum(weight[m.requirement.importance] for m in self.matches)
        got = sum(weight[m.requirement.importance] * credit[m.status] for m in self.matches)
        return got / total


@dataclass(frozen=True)
class CVContext:
    library: Library
    llms: tuple[BaseChatModel, ...]  # primary model + fallbacks
    max_iterations: int = 3
    min_score: int = 8
    max_projects: int = 4
