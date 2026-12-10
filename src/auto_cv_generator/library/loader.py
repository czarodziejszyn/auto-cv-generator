"""Load and validate the career library from disk.

Layout:
    library/
    ├── profile.yaml          # required
    ├── skills.yaml           # optional: {expert: [...], proficient: [...], familiar: [...]}
    ├── projects/*.md         # required, YAML frontmatter + markdown body
    └── experience/*.md       # optional, YAML frontmatter + markdown body
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .models import Experience, Library, Profile, Project, Skill, SkillLevel

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)


class LibraryError(Exception):
    """Raised when the library is missing or invalid. Collects all problems at once."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("\n".join(errors))


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text.strip()
    meta = yaml.safe_load(match.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError("frontmatter must be a YAML mapping")
    return meta, match.group(2).strip()


def _format_validation(path: Path, exc: ValidationError) -> list[str]:
    return [
        f"{path}: {'.'.join(str(p) for p in err['loc']) or '<root>'} — {err['msg']}"
        for err in exc.errors()
    ]


def _load_entries[T: (Project, Experience)](
    directory: Path, model: type[T], errors: list[str]
) -> list[T]:
    entries: list[T] = []
    for path in sorted(directory.glob("*.md")):
        try:
            meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
            if not body:
                errors.append(f"{path}: description (markdown body) is empty")
                continue
            entries.append(model(id=path.stem, description=body, **meta))
        except ValidationError as exc:
            errors.extend(_format_validation(path, exc))
        except (ValueError, yaml.YAMLError) as exc:
            errors.append(f"{path}: {exc}")
    return entries


def _load_skills(path: Path, errors: list[str]) -> list[Skill]:
    if not path.exists():
        return []
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        skills: list[Skill] = []
        for level, names in raw.items():
            for item in names or []:
                if isinstance(item, dict):  # {name: PostgreSQL, aliases: [Postgres]}
                    skills.append(Skill(level=SkillLevel(level), **item))
                else:
                    skills.append(Skill(name=str(item), level=SkillLevel(level)))
        return skills
    except ValidationError as exc:
        errors.extend(_format_validation(path, exc))
    except (ValueError, AttributeError, yaml.YAMLError) as exc:
        errors.append(f"{path}: {exc} (expected keys: {', '.join(SkillLevel)})")
    return []


def load_library(root: Path) -> Library:
    errors: list[str] = []
    if not root.is_dir():
        raise LibraryError([f"{root}: library directory not found"])

    profile: Profile | None = None
    profile_path = root / "profile.yaml"
    if not profile_path.exists():
        errors.append(f"{profile_path}: missing (see examples/library/profile.yaml for a template)")
    else:
        try:
            profile = Profile(**(yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}))
        except ValidationError as exc:
            errors.extend(_format_validation(profile_path, exc))
        except yaml.YAMLError as exc:
            errors.append(f"{profile_path}: {exc}")

    projects = _load_entries(root / "projects", Project, errors)
    if not projects and not any("projects" in e for e in errors):
        errors.append(f"{root / 'projects'}: no project files found")
    experience = _load_entries(root / "experience", Experience, errors)
    skills = _load_skills(root / "skills.yaml", errors)

    if errors or profile is None:
        raise LibraryError(errors)
    return Library(profile=profile, projects=projects, experience=experience, skills=skills)
