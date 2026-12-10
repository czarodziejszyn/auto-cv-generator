"""Rich renderables for the terminal: selection table and requirement/gap report."""

from __future__ import annotations

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from auto_cv_generator.graph.schemas import MatchStatus, RequirementMatch
from auto_cv_generator.graph.state import CVState
from auto_cv_generator.library import Library

ICON = {
    MatchStatus.STRONG: "[green]✔[/]",
    MatchStatus.PARTIAL: "[yellow]◐[/]",
    MatchStatus.MISSING: "[red]✘[/]",
}


def _title(lib: Library, entry_id: str) -> str:
    for p in lib.projects:
        if p.id == entry_id:
            return p.title
    for e in lib.experience:
        if e.id == entry_id:
            return f"{e.position} @ {e.company}"
    return entry_id


def header(state: CVState) -> Text:
    a = state.analysis
    assert a
    company = f" @ {a.company}" if a.company else ""
    text = Text.from_markup(f"[bold]{a.role}{company}[/]")
    text.append(f"   seniority: {a.seniority} · language: {a.language}", style="dim")
    return text


def candidates_table(state: CVState, lib: Library, selected_ids: list[str]) -> Table:
    """All candidate projects, numbered, with the current selection marked."""
    table = Table(title="Projects", title_justify="left", show_edge=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("", width=1)
    table.add_column("project", style="bold", no_wrap=True)
    table.add_column("proves", overflow="fold")
    table.add_column("rel.", justify="right", style="dim")
    picked = {p.project_id: p for p in state.selected}
    projects = [c for c in state.candidates if c.kind == "project"]
    for i, cand in enumerate(projects, 1):
        on = cand.entry_id in selected_ids
        proves = [
            m.requirement.name
            for m in state.matches
            if any(e.entry_id == cand.entry_id for e in m.evidence)
        ]
        extra = (
            " [cyan](+ added to close gaps)[/]"
            if on and picked.get(cand.entry_id) and (picked[cand.entry_id].for_coverage)
            else ""
        )
        table.add_row(
            str(i),
            "[green]●[/]" if on else "[dim]○[/]",
            _title(lib, cand.entry_id) if on else f"[dim]{_title(lib, cand.entry_id)}[/]",
            (", ".join(proves) or "[dim]—[/]") + extra,
            f"{cand.score:.2f}",
        )
    return table


def _short_title(lib: Library, entry_id: str) -> str:
    """Compact name: project title up to the dash ("DocsPilot — RAG …" → "DocsPilot"),
    company for experience."""
    for e in lib.experience:
        if e.id == entry_id:
            return e.company
    return _title(lib, entry_id).split(" — ")[0]


def _evidence(m: RequirementMatch, lib: Library, shown: set[str]) -> str:
    on_cv = [e for e in m.evidence if e.entry_id in shown][:2]
    parts = [
        f"{_short_title(lib, e.entry_id)} [dim]· {e.why}[/]"
        if e.strength == "strong"
        else f"[yellow]{_short_title(lib, e.entry_id)}[/] [dim]· {e.why}[/]"
        for e in on_cv
    ]
    # Mention unselected entries only if they would improve this requirement's status.
    if m.status_within(shown) is not m.status:
        better = [e for e in m.evidence if e.entry_id not in shown and e.strength == m.status]
        parts += [f"[magenta]{_short_title(lib, e.entry_id)} (not on CV)[/]" for e in better[:1]]
    return "; ".join(parts) or "[dim]no evidence in library[/]"


def requirements_report(state: CVState, lib: Library) -> RenderableType:
    shown = state.shown_ids(lib)
    table = Table(title="Requirements", title_justify="left", show_edge=False)
    table.add_column("", width=1)
    table.add_column("requirement", style="bold")
    table.add_column("", style="dim")
    table.add_column("evidence on CV", overflow="fold")
    ordered = sorted(state.matches, key=lambda m: m.requirement.importance != "must_have")
    for m in ordered:
        imp = "must" if m.requirement.importance == "must_have" else "nice"
        table.add_row(
            ICON[m.status_within(shown)], m.requirement.name, imp, _evidence(m, lib, shown)
        )

    tips = Table.grid(padding=(0, 1))
    tips.add_column()
    tips.add_column(overflow="fold")
    for m in ordered:
        status = m.status_within(shown)
        if status is MatchStatus.STRONG:
            continue
        if m.status is MatchStatus.STRONG:  # strong in library, but that entry isn't selected
            tip = "Proven in your library, but that project isn't on this CV."
        else:
            tip = m.note or ""
        tips.add_row(ICON[status], f"[bold]{m.requirement.name}[/] — {tip}")

    fit = Text.from_markup(
        f"CV fit [bold]{state.cv_fit(lib):.0%}[/]   "
        f"[dim](whole library: {state.library_fit:.0%} · must-haves weigh double, "
        f"partial counts half)[/]"
    )
    parts: list[RenderableType] = [table, Text()]
    if tips.row_count:
        parts += [Text("Gaps & tips", style="bold underline"), tips, Text()]
    parts.append(fit)
    return Group(*parts)
