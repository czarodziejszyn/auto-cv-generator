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
    STRONG = "strong"  # clear evidence in the library
    PARTIAL = "partial"  # related or weak evidence
    MISSING = "missing"  # no evidence


class RequirementMatch(BaseModel):
    requirement: Requirement
    status: MatchStatus
    evidence: list[str] = Field(
        default=[], description="IDs of library projects/experience/skills supporting it."
    )
    note: str | None = Field(
        default=None, description="For gaps: a concrete tip how to close or reframe it."
    )


class ProjectPick(BaseModel):
    project_id: str
    relevance: float = Field(ge=0, le=1)
    reason: str = Field(description="One sentence: which requirements this project proves.")


class ProjectSelection(BaseModel):
    picks: list[ProjectPick] = Field(description="Best projects, most relevant first.")


# ── CV content ────────────────────────────────────────────────────────────────
# The LLM writes only the tailored text. Static facts (dates, links, contact, education)
# are taken from the library at render time, keyed by the IDs below.


class SkillGroup(BaseModel):
    category: str = Field(description="e.g. 'Languages', 'AI / LLM', 'DevOps'.")
    items: list[str]


class CVProject(BaseModel):
    project_id: str
    tech: list[str] = Field(description="Subset of the project's tech, most relevant first.")
    bullets: list[str] = Field(description="2-4 achievement-oriented bullets, facts from source.")


class CVExperience(BaseModel):
    experience_id: str
    bullets: list[str]


class CVDraft(BaseModel):
    headline: str = Field(description="Professional headline aligned with the offer's role.")
    summary: str = Field(description="2-3 sentence profile summary.")
    skills: list[SkillGroup]
    projects: list[CVProject]
    experience: list[CVExperience] = []


class Critique(BaseModel):
    score: int = Field(ge=1, le=10, description="Overall fit and quality of the CV.")
    issues: list[str] = Field(description="Concrete problems, most important first.")
    unsupported_claims: list[str] = Field(
        default=[], description="Statements not backed by the source library (hallucinations)."
    )
