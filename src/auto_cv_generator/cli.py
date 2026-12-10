from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from auto_cv_generator.library import Library, LibraryError, load_library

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


def main() -> None:
    app()
