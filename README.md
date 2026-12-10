# Auto CV Generator

A terminal app that tailors your CV to a job offer. Paste an offer, and an agentic
**LangGraph** pipeline picks your most relevant projects from a personal career library
(**RAG** over a vector store), writes a CV, refines it in an **LLM critic loop**, and reports
which requirements you don't meet yet.

> **Status:** work in progress. The library format, graph state and `cv library` command are done;
> the pipeline nodes are being built step by step (see [Roadmap](#roadmap)).

## How it works

```mermaid
flowchart LR
    A[parse_offer] --> B[retrieve<br/>RAG]
    B --> C[select_projects]
    C --> D{{human approval}}
    D --> E[match_requirements]
    E --> F[write_cv]
    F --> G[critic]
    G -- score < threshold --> F
    G -- approved --> H[render PDF<br/>+ gap report]
```

- **Single source of truth:** everything in the CV comes from your library. The LLM selects,
  condenses and rephrases it but never invents experience, and the critic flags unsupported claims.
- **Gap analysis:** every requirement is marked as strong, partial or missing, with tips for
  closing each gap.
- **Language-aware:** Polish offers get a Polish CV and English offers an English one.

## Quick start

```bash
uv sync
cp examples/library/profile.yaml library/profile.yaml  # fill in your data (gitignored)
uv run cv library                                      # validate your library
```

Want to try it without writing your own library first? `examples/library/` holds a complete
**fictional** persona (8 projects, 2 jobs). Pass `-l examples/library` to any command.

## Career library

```
library/
├── profile.yaml          # personal data, education, languages (gitignored)
├── skills.yaml           # optional: skills grouped by level
├── projects/*.md         # one file per project, as detailed as you like
└── experience/*.md       # one file per job / internship
```

Projects and experience are markdown files with YAML frontmatter. The file name is the ID.

```markdown
---
title: AutoFPL-Manager
summary: One-line description used for listings and retrieval.
tech: [Python, LightGBM, Docker]
tags: [machine-learning]
start: 2025-03          # YYYY, YYYY-MM or "present"
end: 2025-08
links:
  - { label: GitHub, url: "https://github.com/..." }
---
## Full description
Write in as much detail as you can, because more detail gives the generator more to choose from.
```

Experience files use `company`, `position` and optionally `location` instead of
`title`/`summary`.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```

## Roadmap

- [x] Library format, validation and `cv library`
- [x] Graph state and structured output schemas
- [ ] `cv ingest`: index the library into Chroma
- [ ] Offer parsing and requirement extraction
- [ ] Project retrieval and selection with human-in-the-loop approval
- [ ] CV writer and critic loop
- [ ] PDF rendering, gap report and run history
