from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from auto_cv_generator.library import Library, LibraryError, load_library
from auto_cv_generator.llm import LLMConfigError, get_chat_models, model_specs
from auto_cv_generator.retrieval import LibraryIndex, index_dir

app = typer.Typer(
    help="Tailor your CV to a job offer — LangGraph + RAG.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

LibraryOpt = Annotated[
    Path,
    typer.Option(
        "--library",
        "-l",
        envvar="CV_LIBRARY",
        help="Path to your career library.",
        file_okay=False,
    ),
]
DEFAULT_LIBRARY = Path("library")

OutputOpt = Annotated[
    Path,
    typer.Option(
        "--output", "-o", envvar="CV_OUTPUT", help="Folder for generated runs.", file_okay=False
    ),
]
DEFAULT_OUTPUT = Path("output")

RunLibraryOpt = Annotated[
    Path | None,
    typer.Option(
        "--library",
        "-l",
        help="Library to render with. Default: the one the run was generated from.",
        file_okay=False,
    ),
]

RunArg = Annotated[
    str | None,
    typer.Argument(help="Run number from `cv list` (1 = newest) or folder name. Default: latest."),
]


@app.callback()
def _root() -> None:
    """Tailor your CV to a job offer — LangGraph + RAG."""


def _load(path: Path) -> Library:
    try:
        return load_library(path)
    except LibraryError as exc:
        console.print(f"[bold red]✘ Library has {len(exc.errors)} problem(s):[/]")
        for err in exc.errors:
            console.print(f"  [red]•[/] {err}")
        raise typer.Exit(1) from exc


@app.command()
def library(path: LibraryOpt = DEFAULT_LIBRARY) -> None:
    """Validate the career library and show what's in it."""
    lib = _load(path)
    console.print(f"[bold green]✔[/] Library for [bold]{lib.profile.name}[/] is valid\n")

    projects = Table(title="Projects", title_justify="left", show_lines=False)
    projects.add_column("id", style="cyan", no_wrap=True)
    projects.add_column("title", style="bold")
    projects.add_column("period", style="dim", no_wrap=True)
    projects.add_column("tech")
    for p in lib.projects:
        period = " – ".join(x for x in (p.start, p.end) if x) or "—"
        projects.add_row(p.id, p.title, period, ", ".join(p.tech))
    console.print(projects)

    if lib.experience:
        exp = Table(title="Experience", title_justify="left")
        exp.add_column("id", style="cyan")
        exp.add_column("position", style="bold")
        exp.add_column("company")
        for e in lib.experience:
            exp.add_row(e.id, e.position, e.company)
        console.print(exp)

    console.print(
        f"\n[dim]{len(lib.projects)} projects · {len(lib.experience)} experience · "
        f"{len(lib.skills)} skills · {len(lib.all_tech())} distinct technologies[/]"
    )
    if not LibraryIndex.is_current(lib, path):
        console.print("[yellow]! Search index is missing or outdated — run `cv ingest`.[/]")


@app.command()
def ingest(path: LibraryOpt = DEFAULT_LIBRARY) -> None:
    """Index the library into the vector store (run after editing the library)."""
    lib = _load(path)
    with console.status("Loading embedding model and indexing…"):
        _, n_chunks = LibraryIndex.build(lib, path)
    n_entries = len(lib.projects) + len(lib.experience)
    console.print(
        f"[bold green]✔[/] Indexed {n_entries} entries as {n_chunks} chunks → {index_dir(path)}"
    )


@app.command()
def search(
    queries: Annotated[list[str], typer.Argument(help="One or more queries, e.g. skills.")],
    path: LibraryOpt = DEFAULT_LIBRARY,
    top: Annotated[int, typer.Option("--top", "-n", help="Entries to show.")] = 5,
) -> None:
    """Rank library entries against queries (debug view of retrieval)."""
    lib = _load(path)
    if not LibraryIndex.is_current(lib, path):
        console.print("[bold red]✘[/] Index is missing or outdated — run `cv ingest` first.")
        raise typer.Exit(1)
    with console.status("Searching…"):
        hits = LibraryIndex(lib, path).search(queries)

    table = Table(title=f"Top matches for: {' · '.join(queries)}", title_justify="left")
    table.add_column("score", justify="right", style="bold")
    table.add_column("entry", style="cyan", no_wrap=True)
    table.add_column("kind", style="dim")
    table.add_column("best sections")
    for hit in hits[:top]:
        table.add_row(f"{hit.score:.2f}", hit.entry_id, hit.kind, ", ".join(hit.sections[:3]))
    console.print(table)


OfferFileOpt = Annotated[
    Path | None,
    typer.Option(
        "--file", "-f", help="Read the offer from a file instead of pasting it.", dir_okay=False
    ),
]


def _read_offer(file: Path | None) -> str:
    if file:
        text = file.read_text(encoding="utf-8")
    else:
        console.print("[bold]Paste the job offer[/], then press [bold]Ctrl+D[/] on an empty line:")
        text = sys.stdin.read()
    if not text.strip():
        console.print("[bold red]✘[/] The offer is empty.")
        raise typer.Exit(1)
    return text


def _llm(role: str = "default"):
    try:
        return get_chat_models(role)
    except LLMConfigError as exc:
        console.print(f"[bold red]✘ LLM not configured:[/] {exc}")
        raise typer.Exit(1) from exc


def _model_failure(exc: Exception) -> typer.Exit:
    """Readable message when every model in the chain failed."""
    msg = str(exc)
    if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
        hint = (
            "Daily free-tier quota is used up for the models in CV_MODEL (20 requests/day per "
            "model). Wait for the reset, add other models to CV_MODEL, or enable billing on the "
            "API key's Google Cloud project."
        )
    elif "UNAVAILABLE" in msg or "503" in msg or "DEADLINE" in msg:
        hint = "The models are overloaded right now. Try again in a few minutes."
    else:
        hint = msg[:300]
    console.print(f"\n[bold red]✘ All models failed.[/] {hint}")
    return typer.Exit(1)


@app.command()
def analyze(file: OfferFileOpt = None) -> None:
    """Extract role and requirements from a job offer (first step of `generate`)."""
    from auto_cv_generator.graph.nodes import analyze_offer

    text = _read_offer(file)
    llms = _llm()
    with console.status(f"Analyzing offer with {model_specs()[0]}…"):
        try:
            analysis = analyze_offer(llms, text)
        except Exception as exc:
            raise _model_failure(exc) from exc

    company = f" @ {analysis.company}" if analysis.company else ""
    console.print(
        f"\n[bold]{analysis.role}{company}[/]  "
        f"[dim]seniority:[/] {analysis.seniority}  [dim]language:[/] {analysis.language}\n"
    )
    table = Table(title="Requirements", title_justify="left")
    table.add_column("requirement", style="bold")
    table.add_column("importance")
    table.add_column("category", style="dim")
    for req in sorted(analysis.requirements, key=lambda r: r.importance != "must_have"):
        style = "red" if req.importance == "must_have" else "yellow"
        table.add_row(req.name, f"[{style}]{req.importance}[/]", req.category)
    console.print(table)
    console.print(f"[dim]ATS keywords:[/] {', '.join(analysis.keywords)}")


_STEP_MESSAGES = {
    "parse_offer": "Analyzing the offer…",
    "retrieve": "Searching your library…",
    "match_requirements": "Matching requirements against your experience…",
    "select_projects": "Selecting projects…",
    "write_cv": "Writing the CV…",
    "critic": "Reviewing the draft (recruiter + fact-check)…",
    "render": "Rendering PDF…",
}


def _step_summary(node: str, update: dict) -> str | None:
    if node == "parse_offer":
        a = update["analysis"]
        must = sum(r.importance == "must_have" for r in a.requirements)
        company = f" @ {a.company}" if a.company else ""
        return (
            f"Offer analyzed: {a.role}{company} · {len(a.requirements)} requirements "
            f"({must} must-have)"
        )
    if node == "retrieve":
        n = sum(c.kind == "project" for c in update["candidates"])
        return f"Shortlisted {n} candidate projects"
    if node == "match_requirements":
        counts = {"strong": 0, "partial": 0, "missing": 0}
        for m in update["matches"]:
            counts[m.status] += 1
        return (
            f"Matched requirements: {counts['strong']} strong · {counts['partial']} partial · "
            f"{counts['missing']} missing"
        )
    if node == "select_projects":
        picks = update["selected"]
        extra = sum(p.for_coverage for p in picks)
        more = f" (+{extra} added to close gaps)" if extra else ""
        return f"Selected {len(picks)} projects{more}"
    if node == "write_cv":
        return f"Draft {update['iteration']} written"
    if node == "critic":
        c = update["critique"]
        if update.get("review_failed"):
            return "[yellow]Critic unavailable — review skipped[/] (see report.md)"
        if update["approved"]:
            return f"Critic: [bold]{c.score}/10[/] — approved"
        claims = (
            f", {len(c.unsupported_claims)} unsupported claim(s)" if c.unsupported_claims else ""
        )
        top = "".join(f"\n    [dim]· {i}[/]" for i in c.issues[:3])
        return f"Critic: [bold]{c.score}/10[/] — {len(c.issues)} issue(s){claims}{top}"
    if node == "render":
        return f"Rendered → {update['output_dir']}"
    return None


def _ask_selection(state, lib: Library) -> list[str]:
    """Interactive approval of the project selection. Returns the final project IDs."""
    from rich.prompt import Prompt

    from auto_cv_generator.report import candidates_table

    projects = [c.entry_id for c in state.candidates if c.kind == "project"]
    selected = [p.project_id for p in state.selected]
    while True:
        console.print()
        console.print(candidates_table(state, lib, selected))
        answer = Prompt.ask(
            "\nUse this selection? [bold]y[/]es / [bold]e[/]dit / [bold]q[/]uit",
            choices=["y", "e", "q"],
            default="y",
            show_choices=False,
        )
        if answer == "y":
            return selected
        if answer == "q":
            raise typer.Exit(0)
        raw = Prompt.ask("Project numbers in CV order, e.g. [bold]1 3 4[/]")
        try:
            chosen = [projects[int(x) - 1] for x in raw.replace(",", " ").split()]
        except (ValueError, IndexError):
            console.print("[red]Use numbers from the # column.[/]")
            continue
        if chosen:
            selected = list(dict.fromkeys(chosen))  # dedupe, keep order


@app.command()
def generate(
    file: OfferFileOpt = None,
    path: LibraryOpt = DEFAULT_LIBRARY,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Accept the project selection without asking.")
    ] = False,
    output: OutputOpt = DEFAULT_OUTPUT,
) -> None:
    """Tailor a CV to a job offer: analysis, project selection, writing, review and PDF."""
    import uuid

    from langgraph.types import Command

    from auto_cv_generator.graph import CVContext, CVState, build_graph
    from auto_cv_generator.graph.builder import make_checkpointer
    from auto_cv_generator.report import header, requirements_report

    lib = _load(path)
    text = _read_offer(file)
    llms = _llm()

    with console.status("Loading search index…"):
        if LibraryIndex.is_current(lib, path):
            index = LibraryIndex(lib, path)
        else:
            console.print("[yellow]![/] Library changed since last ingest, re-indexing…")
            index, _ = LibraryIndex.build(lib, path)

    graph = build_graph(checkpointer=make_checkpointer())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    context = CVContext(
        library=lib,
        llms=tuple(llms),
        critic_llms=tuple(_llm("critic")),
        index=index,
        output_root=output,
    )
    console.print(f"[dim]Model: {model_specs()[0]} (+{len(llms) - 1} fallbacks)[/]")

    graph_input: object = {"offer_text": text, "library_root": path.resolve()}
    while True:
        with console.status(_STEP_MESSAGES["parse_offer"]) as status:
            started = time.perf_counter()
            stream = graph.stream(graph_input, config, context=context, stream_mode="updates")
            try:
                for chunk in stream:
                    for node, update in chunk.items():
                        if node == "__interrupt__" or not update:
                            continue
                        took = time.perf_counter() - started
                        if summary := _step_summary(node, update):
                            console.print(f"[green]✔[/] {summary} [dim]{took:.1f}s[/]")
                        started = time.perf_counter()
                        nxt = graph.get_state(config).next
                        if nxt and nxt[0] in _STEP_MESSAGES:
                            status.update(_STEP_MESSAGES[nxt[0]])
            except Exception as exc:
                raise _model_failure(exc) from exc

        snapshot = graph.get_state(config)
        if not snapshot.next:
            break
        state = CVState.model_validate(snapshot.values)
        if snapshot.next[0] == "approve_selection":
            ids = [p.project_id for p in state.selected] if yes else _ask_selection(state, lib)
            graph_input = Command(resume=ids)

    final = CVState.model_validate(graph.get_state(config).values)
    console.print()
    console.print(header(final))
    console.print()
    console.print(requirements_report(final, lib))

    best = final.best_critique
    console.print()
    if final.review_failed:
        console.print(
            "[yellow]![/] The CV was [bold]not reviewed[/]: every critic model failed "
            "(free-tier daily quota?). Read it carefully before sending."
        )
    elif best and not final.approved:
        console.print(
            f"[yellow]![/] No draft reached {context.min_score}/10 in {final.iteration} attempts; "
            f"saved the best one ({best.score}/10). Remaining issues are in report.md."
        )
    if best and best.unsupported_claims:
        console.print("[bold red]! Verify these claims before sending:[/]")
        for claim in best.unsupported_claims:
            console.print(f"  [red]•[/] {claim}")
    if final.output_dir:
        out = final.output_dir
        console.print(
            f"[bold green]✔ CV ready:[/] {out / 'cv.pdf'}\n"
            f"  [dim]also: cv.md (for job portals) · report.md (gaps & review) · offer.txt[/]"
        )


# ── run history ───────────────────────────────────────────────────────────────


def _run_library(run, path: Path | None) -> Library:
    return _load(path or run.state.library_root or DEFAULT_LIBRARY)


def _find(output: Path, ref: str | None):
    from auto_cv_generator.history import RunNotFound, find_run

    try:
        return find_run(output, ref)
    except RunNotFound as exc:
        console.print(f"[bold red]✘[/] {exc}")
        raise typer.Exit(1) from exc


@app.command("list")
def list_(output: OutputOpt = DEFAULT_OUTPUT) -> None:
    """List generated CVs, newest first."""
    from auto_cv_generator.history import list_runs

    runs = list_runs(output)
    if not runs:
        console.print(f"[dim]No runs in {output}/ yet — create one with `cv generate`.[/]")
        return
    table = Table(title_justify="left", show_edge=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("company", style="bold")
    table.add_column("role")
    table.add_column("lang", justify="center")
    table.add_column("projects", justify="right")
    table.add_column("review", justify="right")
    table.add_column("folder", style="cyan", no_wrap=True)
    for i, run in enumerate(runs, 1):
        s = run.state
        a = s.analysis
        c = s.best_critique
        if s.review_failed:
            review = "[yellow]skipped[/]"
        elif c:
            style = "green" if s.approved else "yellow"
            review = f"[{style}]{c.score}/10[/]"
        else:
            review = "—"
        table.add_row(
            str(i),
            (a.company if a else None) or "—",
            a.role if a else "—",
            a.language if a else "",
            str(len(s.selected)),
            review,
            run.name,
        )
    console.print(table)


@app.command()
def show(
    run: RunArg = None, output: OutputOpt = DEFAULT_OUTPUT, path: RunLibraryOpt = None
) -> None:
    """Show the requirement & gap report of a run."""
    from auto_cv_generator.report import header, requirements_report

    r = _find(output, run)
    lib = _run_library(r, path)
    console.print(f"[dim]{r.path}[/]\n")
    console.print(header(r.state))
    console.print()
    console.print(requirements_report(r.state, lib))
    c = r.state.best_critique
    if c and c.issues:
        console.print(f"\n[bold]Critic ({c.score}/10) remaining issues:[/]")
        for issue in c.issues:
            console.print(f"  [dim]·[/] {issue}")


@app.command()
def render(
    run: RunArg = None, output: OutputOpt = DEFAULT_OUTPUT, path: RunLibraryOpt = None
) -> None:
    """Re-render a run's PDF and Markdown with the current library and template (no LLM calls).

    Useful after changing contact details, links or dates in the library, or the template."""
    from auto_cv_generator.render import render_run

    r = _find(output, run)
    lib = _run_library(r, path)
    known = {p.id for p in lib.projects}
    missing = [p.project_id for p in r.state.selected if p.project_id not in known]
    if missing:
        console.print(
            f"[bold red]✘[/] Projects used by this run are no longer in the library: "
            f"{', '.join(missing)}. Use the library the run was generated from (-l)."
        )
        raise typer.Exit(1)
    render_run(r.state, lib, r.path)
    console.print(f"[bold green]✔[/] Re-rendered {r.path / 'cv.pdf'}")


@app.command("open")
def open_(run: RunArg = None, output: OutputOpt = DEFAULT_OUTPUT) -> None:
    """Open a run's PDF in the default viewer."""
    r = _find(output, run)
    pdf = r.path / "cv.pdf"
    if typer.launch(str(pdf)) != 0:
        console.print(f"[yellow]![/] Could not open a viewer. The PDF is at {pdf}")


def main() -> None:
    app()
