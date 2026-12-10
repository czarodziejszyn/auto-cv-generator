from __future__ import annotations

import sys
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


def _llm():
    try:
        return get_chat_models()
    except LLMConfigError as exc:
        console.print(f"[bold red]✘ LLM not configured:[/] {exc}")
        raise typer.Exit(1) from exc


@app.command()
def analyze(file: OfferFileOpt = None) -> None:
    """Extract role and requirements from a job offer (first step of `generate`)."""
    from auto_cv_generator.graph.nodes import analyze_offer

    text = _read_offer(file)
    llms = _llm()
    with console.status(f"Analyzing offer with {model_specs()[0]}…"):
        analysis = analyze_offer(llms, text)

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


def main() -> None:
    app()
