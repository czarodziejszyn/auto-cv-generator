"""Structured outputs produced by the graph's LLM nodes.

Each model is used with `llm.with_structured_output(...)`, so field descriptions double as
instructions for the model — keep them precise.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

# ── Offer analysis ────────────────────────────────────────────────────────────


class Importance(StrEnum):
    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"


class RequirementCategory(StrEnum):
    TECHNOLOGY = "technology"  # languages, frameworks, tools, cloud services
    DOMAIN = "domain"  # e.g. "fintech", "computer vision"
    EXPERIENCE = "experience"  # e.g. "3+ years of backend development"
    EDUCATION = "education"
    LANGUAGE = "language"  # spoken languages
    SOFT_SKILL = "soft_skill"


class Requirement(BaseModel):
    name: str = Field(description="Short canonical name, e.g. 'PostgreSQL', not 'Postgres DBs'.")
    importance: Importance
    category: RequirementCategory


class OfferAnalysis(BaseModel):
    company: str | None = Field(default=None, description="Hiring company, if stated.")
    role: str = Field(description="Job title as stated in the offer.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
    language: Literal["pl", "en"] = Field(description="Language the offer is written in.")
    requirements: list[Requirement]
    keywords: list[str] = Field(
        description="Terms an ATS is likely to scan for, in the offer's own wording."
    )


# ── Matching & selection ──────────────────────────────────────────────────────


class MatchStatus(StrEnum):
    STRONG = "strong"  # clear, hands-on evidence
    PARTIAL = "partial"  # related or weak evidence
    MISSING = "missing"  # no evidence


# Pseudo-entry IDs for evidence outside projects/experience.
SKILLS_ID = "skills"
PROFILE_ID = "profile"


class Evidence(BaseModel):
    entry_id: str = Field(description=f"ID of a library entry, or '{SKILLS_ID}' / '{PROFILE_ID}'.")
    strength: Literal["strong", "partial"]
    why: str = Field(description="Short phrase grounded in the entry text.")


class RequirementAssessment(BaseModel):
    """LLM output for one requirement; merged with the Requirement by its ID."""

    requirement_id: str = Field(description="The requirement's ID, e.g. 'R3'.")
    evidence: list[Evidence] = Field(description="Up to 3 entries, strongest first; [] if none.")
    note: str | None = Field(
        default=None, description="For partial/missing: one concrete, honest tip. Else null."
    )


class MatchingResult(BaseModel):
    assessments: list[RequirementAssessment]


class RequirementMatch(BaseModel):
    requirement: Requirement
    evidence: list[Evidence] = []
    note: str | None = None

    @property
    def status(self) -> MatchStatus:
        return status_from(self.evidence)

    def status_within(self, shown: set[str]) -> MatchStatus:
        """Status counting only evidence from entries that appear on the CV."""
        return status_from([e for e in self.evidence if e.entry_id in shown])


def status_from(evidence: list[Evidence]) -> MatchStatus:
    strengths = {e.strength for e in evidence}
    if "strong" in strengths:
        return MatchStatus.STRONG
    return MatchStatus.PARTIAL if strengths else MatchStatus.MISSING


class ProjectPick(BaseModel):
    project_id: str
    relevance: float = Field(description="Retrieval score; 0 if not retrieved.")
    covers: list[str] = Field(description="Requirement names this project provides evidence for.")
    for_coverage: bool = Field(
        default=False, description="Added beyond the target count to cover remaining gaps."
    )


# ── CV content ────────────────────────────────────────────────────────────────
# The LLM writes only the tailored text. Static facts (dates, links, contact, education)
# are taken from the library at render time, keyed by the IDs below.


class SkillGroup(BaseModel):
    category: str = Field(description="Group name in the CV language, e.g. 'AI / LLM', 'DevOps'.")
    items: list[str]


class CVProject(BaseModel):
    project_id: str
    title: str = Field(description="Project title in the CV language; keep product names as-is.")
    role: str | None = Field(default=None, description="The source role, translated; else null.")
    tech: list[str] = Field(description="Subset of the project's tech, most relevant first.")
    bullets: list[str]


class CVExperience(BaseModel):
    experience_id: str
    position: str = Field(description="Job title in the CV language (English titles are common).")
    location: str | None = Field(default=None, description="Source location, translated.")
    bullets: list[str]


class CVEducation(BaseModel):
    index: int = Field(description="Position of the education entry in the source, from 0.")
    degree: str = Field(
        description="Degree and field in the CV language, e.g. 'BSc, Computer Science'."
    )
    notes: list[str] = Field(default=[], description="Source notes, translated and condensed.")


class CVDraft(BaseModel):
    headline: str = Field(description="Professional headline aligned with the offer's role.")
    summary: str = Field(description="2-3 sentence profile summary.")
    skills: list[SkillGroup]
    experience: list[CVExperience]
    projects: list[CVProject]
    education: list[CVEducation] = []
    languages: list[str] = Field(
        default=[],
        description="Spoken languages with levels in the CV language, e.g. 'polski (ojczysty)'.",
    )


class Critique(BaseModel):
    score: int = Field(ge=1, le=10, description="Overall fit and quality of the CV.")
    issues: list[str] = Field(description="Concrete problems, most important first.")
    unsupported_claims: list[str] = Field(
        default=[], description="Statements not backed by the source library (hallucinations)."
    )
