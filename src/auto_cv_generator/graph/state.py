"""LangGraph state and runtime context.

State holds what changes during a run; the context holds dependencies that stay fixed
for the run (library, models, search index, settings). Keeping those out of the state keeps
checkpoints small and the state focused on decisions the graph made.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from auto_cv_generator.library import Library

from .schemas import (
    PROFILE_ID,
    SKILLS_ID,
    Critique,
    CVDraft,
    MatchStatus,
    OfferAnalysis,
    ProjectPick,
    RequirementMatch,
)
from .selection import coverage_ratio

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from auto_cv_generator.retrieval import LibraryIndex


class Candidate(BaseModel):
    entry_id: str
    kind: Literal["project", "experience"]
    score: float


class CVState(BaseModel):
    # input
    offer_text: str
    library_root: Path | None = None  # recorded so history commands can reuse it

    # parse_offer
    analysis: OfferAnalysis | None = None
    # retrieve
    candidates: list[Candidate] = []
    # match_requirements
    matches: list[RequirementMatch] = []
    # select_projects (+ approve_selection)
    selected: list[ProjectPick] = []
    # write_cv / critic loop
    draft: CVDraft | None = None
    critique: Critique | None = None
    iteration: int = 0  # number of drafts written
    approved: bool = False  # latest draft passed review
    review_failed: bool = False  # no critic model was available: render without review
    best_draft: CVDraft | None = None  # best draft so far (rendered if the loop runs out)
    best_critique: Critique | None = None
    # render
    output_dir: Path | None = None
    finished_at: datetime | None = None

    def shown_ids(self, lib: Library) -> set[str]:
        """Entries that appear on the CV: selected projects + always-shown sections."""
        return baseline_ids(lib) | {p.project_id for p in self.selected}

    @property
    def gaps(self) -> list[RequirementMatch]:
        """Requirements the whole library doesn't strongly cover."""
        return [m for m in self.matches if m.status is not MatchStatus.STRONG]

    @property
    def library_fit(self) -> float:
        """Weighted coverage if everything in the library were shown."""
        every = {e.entry_id for m in self.matches for e in m.evidence}
        return coverage_ratio(self.matches, every)

    def cv_fit(self, lib: Library) -> float:
        """Weighted coverage by what is actually on the CV."""
        return coverage_ratio(self.matches, self.shown_ids(lib))


def baseline_ids(lib: Library) -> set[str]:
    """Experience, skills and profile are always on the CV."""
    return {e.id for e in lib.experience} | {SKILLS_ID, PROFILE_ID}


@dataclass(frozen=True)
class CVContext:
    library: Library
    llms: tuple[BaseChatModel, ...]  # primary model + fallbacks
    index: LibraryIndex
    critic_llms: tuple[BaseChatModel, ...] = ()  # empty = use `llms`
    target_projects: int = 4  # filled by relevance even if coverage is complete
    max_projects: int = 6  # hard cap when adding projects to close gaps
    max_candidates: int = 10  # projects passed to the matching LLM
    today: date = field(default_factory=date.today)
    max_iterations: int = 3  # max drafts in the write/critic loop
    min_score: int = 8  # critic score needed to approve a draft
    output_root: Path = Path("output")
    max_pages: dict[str, int] = field(
        default_factory=lambda: {"senior": 2, "lead": 2}  # everyone else: 1
    )

    def page_limit(self, seniority: str) -> int:
        return self.max_pages.get(seniority, 1)
