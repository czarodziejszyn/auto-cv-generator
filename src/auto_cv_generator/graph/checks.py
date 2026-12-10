"""Deterministic draft checks that complement the LLM critic.

These are things code can verify exactly (structure, length, keywords), so they don't depend
on the critic noticing them.
"""

from __future__ import annotations

import re

from auto_cv_generator.library import Library

from .schemas import CVDraft, OfferAnalysis

MAX_BULLET_WORDS = 32


def normalize_draft(draft: CVDraft, project_ids: list[str], lib: Library) -> CVDraft:
    """Keep only known entries, in the approved order. Fixes order silently, reports omissions
    via `check_draft`."""
    by_id = {p.project_id: p for p in draft.projects}
    projects = [by_id[pid] for pid in project_ids if pid in by_id]
    exp_ids = {e.id for e in lib.experience}
    experience = [e for e in draft.experience if e.experience_id in exp_ids]
    return draft.model_copy(update={"projects": projects, "experience": experience})


def _text(draft: CVDraft) -> str:
    parts = [draft.headline, draft.summary]
    parts += [item for g in draft.skills for item in g.items]
    for p in draft.projects:
        parts += [p.title, *p.tech, *p.bullets]
    for e in draft.experience:
        parts += [e.position, *e.bullets]
    return "\n".join(parts)


def _library_text(lib: Library) -> str:
    parts = [s.name for s in lib.skills] + [a for s in lib.skills for a in s.aliases]
    for entry in [*lib.projects, *lib.experience]:
        parts += [*entry.tech, entry.description]
    return "\n".join(parts)


def _contains(text: str, term: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def check_draft(
    draft: CVDraft, analysis: OfferAnalysis, lib: Library, project_ids: list[str]
) -> tuple[list[str], list[str]]:
    """Returns (blocking, advisory) issues. Blocking issues prevent approval."""
    blocking: list[str] = []
    advisory: list[str] = []

    present = {p.project_id for p in draft.projects}
    for pid in project_ids:
        if pid not in present:
            blocking.append(f"Projects: '{lib.project(pid).title}' (id {pid}) is missing.")
    exp_present = {e.experience_id for e in draft.experience}
    for e in lib.experience:
        if e.id not in exp_present:
            blocking.append(f"Experience: '{e.position} at {e.company}' (id {e.id}) is missing.")
    for section in [*draft.projects, *draft.experience]:
        if not section.bullets:
            name = getattr(section, "title", None) or getattr(section, "position", "")
            blocking.append(f"'{name}' has no bullet points.")

    for section in [*draft.projects, *draft.experience]:
        for bullet in section.bullets:
            if len(bullet.split()) > MAX_BULLET_WORDS:
                advisory.append(
                    f"Bullet too long ({len(bullet.split())} words, max {MAX_BULLET_WORDS}): "
                    f"'{bullet[:60]}…'"
                )

    cv_text, lib_text = _text(draft), _library_text(lib)
    missing = [
        kw for kw in analysis.keywords if _contains(lib_text, kw) and not _contains(cv_text, kw)
    ]
    if missing:
        advisory.append(
            "ATS keywords backed by the library but absent from the CV (use them where "
            f"truthful): {', '.join(missing)}"
        )
    return blocking, advisory
