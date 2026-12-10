"""Domain models for the career library — the single source of truth about the candidate.

Everything the generated CV says must be traceable to one of these objects.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field, HttpUrl

# "2025", "2025-03" or "present". YAML may parse a bare year as int, so coerce to str first.
YearMonth = Annotated[
    str,
    BeforeValidator(lambda v: str(v) if v is not None else v),
    Field(pattern=r"^(\d{4}(-(0[1-9]|1[0-2]))?|present)$"),
]


class Link(BaseModel):
    label: str
    url: HttpUrl


class Contact(BaseModel):
    email: str
    phone: str | None = None
    location: str | None = None
    links: list[Link] = []


class LanguageSkill(BaseModel):
    name: str
    level: str  # e.g. "native", "C1"


class Education(BaseModel):
    institution: str
    degree: str
    field: str | None = None
    start: YearMonth | None = None
    end: YearMonth | None = None
    notes: list[str] = []


class Profile(BaseModel):
    """Static personal data, loaded from `profile.yaml`."""

    name: str
    headline: str | None = None
    about: str | None = None
    contact: Contact
    languages: list[LanguageSkill] = []
    education: list[Education] = []
    certificates: list[str] = []
    interests: list[str] = []
    # Data-processing consent at the bottom of the CV. None = standard clause for Polish CVs,
    # none for English; "" = never add one.
    consent: str | None = None


class SkillLevel(StrEnum):
    EXPERT = "expert"
    PROFICIENT = "proficient"
    FAMILIAR = "familiar"


class Skill(BaseModel):
    name: str
    level: SkillLevel
    aliases: list[str] = []


class _LibraryEntry(BaseModel):
    """Shared fields for markdown-backed entries (frontmatter + body)."""

    id: str  # file stem, e.g. "auto-fpl"
    tech: list[str] = []
    tags: list[str] = []
    start: YearMonth | None = None
    end: YearMonth | None = None
    links: list[Link] = []
    description: str  # markdown body — the detailed text the LLM selects and condenses from


class Project(_LibraryEntry):
    title: str
    summary: str  # one-liner used for listings and retrieval
    role: str | None = None


class Experience(_LibraryEntry):
    company: str
    position: str
    location: str | None = None


class Library(BaseModel):
    profile: Profile
    projects: list[Project]
    experience: list[Experience] = []
    skills: list[Skill] = []

    def project(self, project_id: str) -> Project:
        for p in self.projects:
            if p.id == project_id:
                return p
        raise KeyError(project_id)

    def all_tech(self) -> set[str]:
        """Every technology mentioned anywhere in the library (case preserved)."""
        tech = {s.name for s in self.skills}
        for entry in [*self.projects, *self.experience]:
            tech.update(entry.tech)
        return tech
