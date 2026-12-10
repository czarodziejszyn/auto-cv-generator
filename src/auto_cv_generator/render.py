"""Turn a CV draft + library into a document: JSON for the Typst template, Markdown, and PDF.

The LLM's draft supplies only tailored text (headline, summary, skills, bullets).
Everything factual and static (names, dates, contact, links, education) comes from the
library here, so the model cannot get it wrong.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from auto_cv_generator.graph.schemas import CVDraft
from auto_cv_generator.library import Library

if TYPE_CHECKING:
    from auto_cv_generator.graph.state import CVState

Lang = Literal["pl", "en"]

LABELS: dict[str, dict[str, str]] = {
    "en": {
        "summary": "Summary",
        "skills": "Skills",
        "experience": "Experience",
        "projects": "Projects",
        "education": "Education",
        "languages_certificates": "Languages & certificates",
        "languages": "Languages",
        "certificates": "Certificates",
        "present": "present",
    },
    "pl": {
        "summary": "Podsumowanie",
        "skills": "Umiejętności",
        "experience": "Doświadczenie",
        "projects": "Projekty",
        "education": "Wykształcenie",
        "languages_certificates": "Języki i certyfikaty",
        "languages": "Języki",
        "certificates": "Certyfikaty",
        "present": "obecnie",
    },
}

# Standard Polish GDPR consent clause, customary at the bottom of CVs in Poland.
DEFAULT_CONSENT_PL = (
    "Wyrażam zgodę na przetwarzanie moich danych osobowych dla potrzeb niezbędnych do "
    "realizacji procesu rekrutacji zgodnie z Rozporządzeniem Parlamentu Europejskiego i Rady "
    "(UE) 2016/679 z dnia 27 kwietnia 2016 r. w sprawie ochrony osób fizycznych w związku z "
    "przetwarzaniem danych osobowych i w sprawie swobodnego przepływu takich danych oraz "
    "uchylenia dyrektywy 95/46/WE (RODO)."
)

TEMPLATE_DIR = files("auto_cv_generator") / "templates"


def format_period(start: str | None, end: str | None, lang: Lang) -> str:
    def fmt(value: str) -> str:
        if value == "present":
            return LABELS[lang]["present"]
        year, _, month = value.partition("-")
        return f"{month}.{year}" if month else year

    return " – ".join(fmt(v) for v in (start, end) if v)


def _sort_key(start: str | None) -> str:
    return start or "0000"


def build_document(
    draft: CVDraft, lib: Library, project_ids: list[str], lang: Lang
) -> dict[str, Any]:
    p = lib.profile
    draft_projects = {cp.project_id: cp for cp in draft.projects}
    draft_experience = {ce.experience_id: ce for ce in draft.experience}

    experience = []
    for e in sorted(lib.experience, key=lambda e: _sort_key(e.start), reverse=True):
        ce = draft_experience.get(e.id)
        experience.append(
            {
                "position": ce.position if ce else e.position,
                "company": e.company,
                "location": (ce.location if ce and ce.location else e.location),
                "period": format_period(e.start, e.end, lang),
                "bullets": ce.bullets if ce else [],
            }
        )

    projects = []
    for pid in project_ids:
        proj = lib.project(pid)
        cp = draft_projects.get(pid)
        projects.append(
            {
                "title": cp.title if cp else proj.title,
                "role": (cp.role if cp and cp.role else proj.role),
                "period": format_period(proj.start, proj.end, lang),
                "links": [{"label": link.label, "url": str(link.url)} for link in proj.links],
                "tech": cp.tech if cp else proj.tech,
                "bullets": cp.bullets if cp else [],
            }
        )

    draft_education = {ce.index: ce for ce in draft.education}
    education = []
    for i, e in enumerate(p.education):
        ce = draft_education.get(i)
        education.append(
            {
                "degree": ce.degree if ce else ", ".join(x for x in (e.degree, e.field) if x),
                "institution": e.institution,
                "period": format_period(e.start, e.end, lang),
                # Translated notes only if they map 1:1 to the source notes (no additions).
                "notes": ce.notes if ce and len(ce.notes) == len(e.notes) else e.notes,
            }
        )

    consent = p.consent if p.consent is not None else (DEFAULT_CONSENT_PL if lang == "pl" else "")
    return {
        "lang": lang,
        "labels": LABELS[lang],
        "name": p.name,
        "headline": draft.headline or p.headline,
        "contact": {
            "email": p.contact.email,
            "phone": p.contact.phone,
            "location": p.contact.location,
            "links": [{"label": link.label, "url": str(link.url)} for link in p.contact.links],
        },
        "summary": draft.summary,
        "skills": [{"category": g.category, "items": g.items} for g in draft.skills if g.items],
        "experience": experience,
        "projects": projects,
        "education": education,
        "languages": draft.languages or [f"{x.name} ({x.level})" for x in p.languages],
        "certificates": p.certificates,
        "consent": consent or None,
    }


def document_markdown(doc: dict[str, Any]) -> str:
    """Plain Markdown version: for the critic, and handy for pasting into job portals."""
    lab = doc["labels"]
    c = doc["contact"]
    contact = [c["email"], c["phone"], c["location"], *(link["url"] for link in c["links"])]
    out = [
        f"# {doc['name']}",
        f"**{doc['headline']}**" if doc["headline"] else "",
        " | ".join(x for x in contact if x),
        "",
    ]

    def section(title: str) -> None:
        out.extend([f"## {title}", ""])

    if doc["summary"]:
        section(lab["summary"])
        out.extend([doc["summary"], ""])
    if doc["skills"]:
        section(lab["skills"])
        out.extend([f"- **{g['category']}:** {', '.join(g['items'])}" for g in doc["skills"]])
        out.append("")
    if doc["experience"]:
        section(lab["experience"])
        for e in doc["experience"]:
            loc = f", {e['location']}" if e["location"] else ""
            out.append(f"### {e['position']} — {e['company']}{loc} ({e['period']})")
            out.extend([f"- {b}" for b in e["bullets"]] + [""])
    if doc["projects"]:
        section(lab["projects"])
        for p in doc["projects"]:
            period = f" ({p['period']})" if p["period"] else ""
            out.append(f"### {p['title']}{period}")
            if p["tech"]:
                out.append(f"*{', '.join(p['tech'])}*")
            out.extend([f"- {b}" for b in p["bullets"]] + [""])
    if doc["education"]:
        section(lab["education"])
        for e in doc["education"]:
            out.append(f"- **{e['degree']}**, {e['institution']} ({e['period']})")
            out.extend([f"  - {n}" for n in e["notes"]])
        out.append("")
    if doc["languages"]:
        out.append(f"**{lab['languages']}:** {', '.join(doc['languages'])}")
    if doc["certificates"]:
        out.append(f"**{lab['certificates']}:** {', '.join(doc['certificates'])}")
    if doc["consent"]:
        out.extend(["", f"<sub>{doc['consent']}</sub>"])
    return "\n".join(out).strip() + "\n"


def _compile(doc: dict[str, Any], **kwargs: Any) -> Any:
    import typst

    return typst.compile(
        str(TEMPLATE_DIR / "cv.typ"),
        font_paths=[str(TEMPLATE_DIR / "fonts")],
        ignore_system_fonts=True,  # same output on every machine
        sys_inputs={"data": json.dumps(doc, ensure_ascii=False)},
        **kwargs,
    )


def render_pdf(doc: dict[str, Any], output: Path) -> None:
    _compile(doc, output=str(output))


def page_count(doc: dict[str, Any]) -> int:
    """Pages the rendered CV takes (SVG export returns one image per page; ~20 ms)."""
    pages = _compile(doc, format="svg")
    return len(pages) if isinstance(pages, list) else 1


def output_dir_for(root: Path, company: str | None, role: str, today: date) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", (company or role).lower()).strip("-")[:40] or "cv"
    base = root / f"{today.isoformat()}_{slug}"
    path, n = base, 2
    while path.exists():
        path, n = base.with_name(f"{base.name}-{n}"), n + 1
    return path


def render_run(state: CVState, lib: Library, out: Path) -> None:
    """(Re)write cv.pdf, cv.md and report.md for a finished run into `out`."""
    from auto_cv_generator.report import report_markdown

    assert state.analysis
    draft = state.best_draft or state.draft
    assert draft
    ids = [p.project_id for p in state.selected]
    doc = build_document(draft, lib, ids, state.analysis.language)
    render_pdf(doc, out / "cv.pdf")
    (out / "cv.md").write_text(document_markdown(doc), encoding="utf-8")
    (out / "report.md").write_text(report_markdown(state, lib), encoding="utf-8")


def write_outputs(state: CVState, lib: Library, root: Path, today: date) -> Path:
    """Create a new output folder with cv.pdf, cv.md, report.md, offer.txt and run.json."""
    assert state.analysis
    out = output_dir_for(root, state.analysis.company, state.analysis.role, today)
    out.mkdir(parents=True)
    render_run(state, lib, out)
    (out / "offer.txt").write_text(state.offer_text, encoding="utf-8")
    run = state.model_copy(update={"output_dir": out, "finished_at": datetime.now()})
    (out / "run.json").write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return out
