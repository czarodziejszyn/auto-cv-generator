"""Graph nodes. Each node is a thin wrapper around a plain function that takes its
dependencies explicitly, so the logic can be used and tested outside the graph."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from auto_cv_generator.library import Experience, Library, Project
from auto_cv_generator.llm import structured

from . import selection
from .checks import check_draft, normalize_draft
from .prompts import CRITIC, FEEDBACK_BLOCK, MATCH_REQUIREMENTS, PARSE_OFFER, WRITE_CV
from .schemas import (
    PROFILE_ID,
    SKILLS_ID,
    Critique,
    CVDraft,
    MatchingResult,
    MatchStatus,
    OfferAnalysis,
    RequirementCategory,
    RequirementMatch,
)
from .state import Candidate, CVContext, CVState, baseline_ids

# ── parse_offer ───────────────────────────────────────────────────────────────


def analyze_offer(llms: Sequence[BaseChatModel], offer_text: str) -> OfferAnalysis:
    chain = PARSE_OFFER | structured(llms, OfferAnalysis)
    result = chain.invoke({"offer": offer_text.strip()})
    if not isinstance(result, OfferAnalysis):  # some providers return dicts
        result = OfferAnalysis.model_validate(result)
    return result


def parse_offer(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    return {"analysis": analyze_offer(runtime.context.llms, state.offer_text)}


# ── retrieve ──────────────────────────────────────────────────────────────────

# Answered from the profile, not from project text.
_NOT_SEARCHABLE = {RequirementCategory.LANGUAGE, RequirementCategory.EDUCATION}


def retrieve(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    """Shortlist projects via hybrid search; experience is always a candidate (always shown)."""
    ctx = runtime.context
    assert state.analysis
    queries = [
        r.name for r in state.analysis.requirements if r.category not in _NOT_SEARCHABLE
    ] or [state.analysis.role]
    hits = ctx.index.search(queries, kind="project")[: ctx.max_candidates]
    candidates = [Candidate(entry_id=h.entry_id, kind="project", score=h.score) for h in hits]
    candidates += [
        Candidate(entry_id=e.id, kind="experience", score=0.0) for e in ctx.library.experience
    ]
    return {"candidates": candidates}


# ── match_requirements ────────────────────────────────────────────────────────


def _period(entry: Project | Experience) -> str:
    return " – ".join(x for x in (entry.start, entry.end) if x) or "dates unknown"


def format_entries(lib: Library, entry_ids: Sequence[str]) -> str:
    blocks = []
    for eid in entry_ids:
        entry = next(e for e in [*lib.projects, *lib.experience] if e.id == eid)
        if isinstance(entry, Project):
            head = f"[{eid}] project: {entry.title} ({_period(entry)})"
        else:
            head = f"[{eid}] experience: {entry.position} at {entry.company} ({_period(entry)})"
        blocks.append(f"### {head}\nTech: {', '.join(entry.tech)}\n{entry.description}")

    by_level: dict[str, list[str]] = {}
    for s in lib.skills:
        by_level.setdefault(s.level, []).append(s.name)
    skills = "; ".join(f"{lvl}: {', '.join(names)}" for lvl, names in by_level.items())
    blocks.append(f"### [{SKILLS_ID}] self-declared skills\n{skills or 'none'}")

    p = lib.profile
    education = "; ".join(
        f"{e.degree} {e.field or ''} at {e.institution} ({e.start or '?'} – {e.end or '?'})"
        for e in p.education
    )
    languages = ", ".join(f"{lang.name} ({lang.level})" for lang in p.languages)
    blocks.append(
        f"### [{PROFILE_ID}] profile\nEducation: {education or 'none'}\n"
        f"Languages: {languages or 'none'}\nCertificates: {', '.join(p.certificates) or 'none'}"
    )
    return "\n\n".join(blocks)


def assess_requirements(
    llms: Sequence[BaseChatModel],
    analysis: OfferAnalysis,
    lib: Library,
    entry_ids: Sequence[str],
    today: date,
) -> list[RequirementMatch]:
    reqs = analysis.requirements
    numbered = "\n".join(
        f"R{i}: {r.name} ({r.importance}, {r.category})" for i, r in enumerate(reqs, 1)
    )
    chain = MATCH_REQUIREMENTS | structured(llms, MatchingResult)
    result = chain.invoke(
        {
            "requirements": numbered,
            "entries": format_entries(lib, entry_ids),
            "today": today.isoformat(),
        }
    )
    if not isinstance(result, MatchingResult):
        result = MatchingResult.model_validate(result)

    # Merge back by ID; drop evidence citing unknown entries (hallucination guard).
    valid_ids = set(entry_ids) | {SKILLS_ID, PROFILE_ID}
    by_id = {a.requirement_id.strip().upper(): a for a in result.assessments}
    matches = []
    for i, req in enumerate(reqs, 1):
        a = by_id.get(f"R{i}")
        evidence = [e for e in (a.evidence if a else []) if e.entry_id in valid_ids]
        matches.append(RequirementMatch(requirement=req, evidence=evidence, note=a and a.note))
    return matches


def match_requirements(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    ctx = runtime.context
    assert state.analysis
    ids = [c.entry_id for c in state.candidates]
    matches = assess_requirements(ctx.llms, state.analysis, ctx.library, ids, ctx.today)
    return {"matches": matches}


# ── select_projects / approve_selection ───────────────────────────────────────


def candidate_relevance(state: CVState) -> dict[str, float]:
    return {c.entry_id: c.score for c in state.candidates if c.kind == "project"}


def select_projects(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    ctx = runtime.context
    picks = selection.select_projects(
        state.matches,
        candidate_relevance(state),
        baseline_ids(ctx.library),
        target=ctx.target_projects,
        maximum=ctx.max_projects,
    )
    return {"selected": picks}


def approve_selection(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    """Human-in-the-loop: pause until the user accepts or edits the project selection.

    Resume with `Command(resume=[project IDs])`; the unchanged list means "accept"."""
    current = [p.project_id for p in state.selected]
    decision = interrupt({"selected": current})
    if list(decision) == current:
        return {}  # keep picks as computed (incl. for_coverage flags)
    relevance = candidate_relevance(state)
    known = {p.id for p in runtime.context.library.projects}
    picks = [selection.make_pick(state.matches, relevance, pid) for pid in decision if pid in known]
    return {"selected": picks}


# ── write_cv / critic ─────────────────────────────────────────────────────────

LANGUAGE_NAMES = {"pl": "Polish", "en": "English"}


def _offer_vars(state: CVState) -> dict[str, str]:
    a = state.analysis
    assert a
    return {
        "role": a.role,
        "company": f" at {a.company}" if a.company else "",
        "seniority": a.seniority,
        "keywords": ", ".join(a.keywords),
        "language": LANGUAGE_NAMES[a.language],
    }


def _source_ids(state: CVState, lib: Library) -> list[str]:
    return [p.project_id for p in state.selected] + [e.id for e in lib.experience]


def draft_markdown(state: CVState, draft: CVDraft, lib: Library) -> str:
    from auto_cv_generator.render import build_document, document_markdown

    assert state.analysis
    ids = [p.project_id for p in state.selected]
    return document_markdown(build_document(draft, lib, ids, state.analysis.language))


def write_cv(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    ctx = runtime.context
    lib = ctx.library
    requirements = "\n".join(
        f"- {m.requirement.name} ({m.requirement.importance}): {m.status}"
        + (f" via {', '.join(e.entry_id for e in m.evidence)}" if m.evidence else "")
        for m in state.matches
    )
    project_ids = ", ".join(
        p.project_id + (" [secondary]" if p.for_coverage else "") for p in state.selected
    )
    feedback = ""
    if state.draft and state.critique:
        issues = [*state.critique.issues]
        issues += [
            f"Unsupported claim, remove or fix: {c}" for c in state.critique.unsupported_claims
        ]
        feedback = FEEDBACK_BLOCK.format(
            previous=draft_markdown(state, state.draft, lib),
            issues="\n".join(f"- {i}" for i in issues),
        )

    chain = WRITE_CV | structured(ctx.llms, CVDraft)
    draft = chain.invoke(
        {
            **_offer_vars(state),
            "requirements": requirements,
            "project_ids": project_ids,
            "experience_ids": ", ".join(e.id for e in lib.experience) or "none",
            "entries": format_entries(lib, _source_ids(state, lib)),
            "feedback": feedback,
        }
    )
    if not isinstance(draft, CVDraft):
        draft = CVDraft.model_validate(draft)
    draft = normalize_draft(draft, [p.project_id for p in state.selected], lib)
    return {"draft": draft, "iteration": state.iteration + 1}


def _known_gaps(state: CVState, lib: Library) -> str:
    shown = state.shown_ids(lib)
    gaps = [
        f"{m.requirement.name} ({m.status_within(shown)})"
        for m in state.matches
        if m.status_within(shown) is not MatchStatus.STRONG
    ]
    return ", ".join(gaps) or "none"


def _rank(critique: Critique, approved: bool) -> tuple[bool, bool, int]:
    return (approved, not critique.unsupported_claims, critique.score)


def critic(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    ctx = runtime.context
    lib = ctx.library
    assert state.draft and state.analysis
    project_ids = [p.project_id for p in state.selected]

    from auto_cv_generator.render import build_document, page_count

    blocking, advisory = check_draft(state.draft, state.analysis, lib, project_ids)
    limit = ctx.page_limit(state.analysis.seniority)
    pages = page_count(build_document(state.draft, lib, project_ids, state.analysis.language))
    if pages > limit:
        blocking.append(
            f"Length: the CV takes {pages} pages, the limit for this seniority is {limit}. "
            "Shorten: fewer/shorter bullets (secondary projects first), tighter summary."
        )

    chain = CRITIC | structured(ctx.critic_llms or ctx.llms, Critique)
    try:
        critique = chain.invoke(
            {
                **_offer_vars(state),
                "requirements": "; ".join(
                    f"{r.name} ({r.importance})" for r in state.analysis.requirements
                ),
                "cv": draft_markdown(state, state.draft, lib),
                "entries": format_entries(lib, _source_ids(state, lib)),
                "gaps": _known_gaps(state, lib),
                "checks": "\n".join(f"- {i}" for i in blocking + advisory) or "- none",
            }
        )
    except Exception as exc:  # every critic model failed (e.g. daily quota): don't fake a review
        critique = Critique(score=1, issues=[*blocking, f"Review skipped: {str(exc)[:200]}"])
        return {
            "critique": critique,
            "approved": False,
            "review_failed": True,
            "best_draft": state.draft,
            "best_critique": critique,
        }
    if not isinstance(critique, Critique):
        critique = Critique.model_validate(critique)

    critique = critique.model_copy(update={"issues": [*blocking, *critique.issues, *advisory]})
    approved = critique.score >= ctx.min_score and not critique.unsupported_claims and not blocking

    update: dict[str, Any] = {"critique": critique, "approved": approved}
    best = state.best_critique
    best_approved = False  # an approved draft ends the loop, so earlier bests weren't approved
    if best is None or _rank(critique, approved) > _rank(best, best_approved):
        update |= {"best_draft": state.draft, "best_critique": critique}
    return update


def review_route(state: CVState, runtime: Runtime[CVContext]) -> str:
    """After critic: render when approved or out of attempts, else rewrite."""
    if state.approved or state.review_failed or state.iteration >= runtime.context.max_iterations:
        return "render"
    return "write_cv"


# ── render ────────────────────────────────────────────────────────────────────


def render(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    from auto_cv_generator.render import write_outputs

    ctx = runtime.context
    out = write_outputs(state, ctx.library, ctx.output_root, ctx.today)
    return {"output_dir": out}
