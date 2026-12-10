from pathlib import Path

import pytest

from auto_cv_generator.library import LibraryError, SkillLevel, load_library
from auto_cv_generator.library.loader import parse_frontmatter

PROFILE = """
name: Test User
contact:
  email: test@example.com
"""

PROJECT = """---
title: Demo
summary: A demo project.
tech: [Python, FastAPI]
start: 2024
end: present
---
## Details
Built things.
"""


@pytest.fixture
def library_dir(tmp_path: Path) -> Path:
    (tmp_path / "projects").mkdir()
    (tmp_path / "profile.yaml").write_text(PROFILE)
    (tmp_path / "projects" / "demo.md").write_text(PROJECT)
    return tmp_path


def test_parse_frontmatter():
    meta, body = parse_frontmatter(PROJECT)
    assert meta["title"] == "Demo"
    assert body.startswith("## Details")


def test_parse_frontmatter_without_header():
    assert parse_frontmatter("just text\n") == ({}, "just text")


def test_load_minimal_library(library_dir: Path):
    lib = load_library(library_dir)
    project = lib.project("demo")
    assert project.start == "2024"  # int year coerced to str
    assert project.end == "present"
    assert "Built things." in project.description
    assert lib.experience == []


def test_skills_file(library_dir: Path):
    (library_dir / "skills.yaml").write_text(
        "expert: [Python]\nproficient:\n  - {name: PostgreSQL, aliases: [Postgres]}\n"
    )
    lib = load_library(library_dir)
    assert {s.name: s.level for s in lib.skills} == {
        "Python": SkillLevel.EXPERT,
        "PostgreSQL": SkillLevel.PROFICIENT,
    }
    assert lib.all_tech() >= {"Python", "PostgreSQL", "FastAPI"}


def test_collects_all_errors(library_dir: Path):
    (library_dir / "profile.yaml").unlink()
    (library_dir / "projects" / "bad.md").write_text("---\ntitle: No summary\n---\nbody\n")
    (library_dir / "projects" / "baddate.md").write_text(
        "---\ntitle: X\nsummary: Y\nstart: March 2024\n---\nbody\n"
    )
    with pytest.raises(LibraryError) as exc_info:
        load_library(library_dir)
    errors = "\n".join(exc_info.value.errors)
    assert "profile.yaml: missing" in errors
    assert "bad.md: summary" in errors
    assert "baddate.md: start" in errors


def test_bundled_example_profile_is_valid(library_dir: Path):
    example = Path(__file__).parents[1] / "library" / "profile.example.yaml"
    (library_dir / "profile.yaml").write_text(example.read_text())
    assert load_library(library_dir).profile.name
