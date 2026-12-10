# Auto CV Generator

[![CI](https://github.com/czarodziejszyn/auto-cv-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/czarodziejszyn/auto-cv-generator/actions/workflows/ci.yml)

A terminal app that tailors your CV to a job offer. Paste an offer, and an agentic
**LangGraph** pipeline picks your most relevant projects from a personal career library
(**RAG** over a vector store), writes a CV, refines it in an **LLM critic loop**, and reports
which requirements you don't meet yet.

> **Status:** the full pipeline works end to end, from pasted offer to PDF and gap report, with
> run history (see [Roadmap](#roadmap)).

## How it works

```mermaid
flowchart LR
    A[parse_offer<br/>LLM] --> B[retrieve<br/>hybrid RAG]
    B --> C[match_requirements<br/>LLM]
    C --> D[select_projects<br/>set cover]
    D --> E{{approve_selection<br/>human-in-the-loop}}
    E --> F[write_cv<br/>LLM]
    F --> G[critic<br/>LLM + rule checks]
    G -- issues --> F
    G -- approved / out of attempts --> H[render<br/>Typst PDF + reports]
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
uv run cv ingest                                       # build the search index
uv run cv search LangChain AWS                         # see which entries match
cp .env.example .env                                   # add a free Gemini API key
uv run cv generate -l examples/library -f examples/offers/ai-engineer-en.txt
```

`cv generate` without `-f` lets you paste the offer, and `--yes` skips the approval prompt.

```bash
uv run cv list                # past runs: company, role, language, critic score
uv run cv show fintrack       # requirement & gap report of a run (number, name or part of it)
uv run cv render              # rebuild the latest PDF with the current library/template, no LLM calls
uv run cv open 2              # open a run's PDF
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

## How projects are selected

The LLM is used for judgement and a deterministic algorithm for optimisation.

1. **`match_requirements` (LLM):** for each requirement, the model cites which library entries
   prove it, as `strong` or `partial`, with a short justification. IDs it invents are discarded.
   This step covers the whole library, so it also produces the gap report.
2. **`select_projects` (greedy weighted set cover):** must-haves weigh 2, nice-to-haves 1;
   strong evidence counts 1, partial 0.5. Experience, skills and profile are always on the CV, so
   they count as already covered.
   - Up to the target (4), each step picks the project with the highest coverage gain plus a
     *showcase* term (how much of the offer the project proves on its own). This way a strong
     project isn't dropped just because a job already covers the same skills.
   - Above the target (up to 6), projects are added **only** while they close a real gap, at
     least a must-have at partial. A complete CV beats a fixed project count.
3. **`approve_selection` (LangGraph `interrupt`):** the graph pauses with a checkpoint, and you
   accept or reorder the projects. The report then shows the evidence that is actually on the
   CV, and flags requirements whose proof sits in a project you left out.

## Writing, review and rendering

- **`write_cv`:** the LLM writes only the tailored text: headline, summary, skill groups and
  bullets, plus translated display fields (job titles, project names, language levels). Dates,
  links, contact details and companies are filled in from the library at render time, so the
  model can't get them wrong.
- **`critic`:** a strict recruiter and fact-checker prompt scores the draft from 1 to 10 and
  lists unsupported claims (with a checklist for misattribution and inflated experience). Code
  checks what can be verified exactly: all approved projects and jobs present, bullet length,
  **page count** (1 page up to mid level, 2 for senior and lead) and ATS keywords that your
  library supports but the CV omits. A draft is approved at score ≥ 8 with no unsupported
  claims and no blocking check. Otherwise the feedback goes back to the writer, for at most 3
  drafts, and the best one is kept. "Lite" models are excluded from the critic, because they
  approve everything.
- **`render`:** [Typst](https://typst.app) (a pip package, no LaTeX needed) builds the PDF
  from JSON data, so CV text can never be interpreted as markup. It bundles IBM Plex Sans (OFL),
  so the PDF looks the same on every machine. Polish CVs get the standard GDPR consent clause in
  the footer; override it with `consent:` in `profile.yaml`, or set it to `""` to drop it.

Each run creates `output/<date>_<company>/` containing `cv.pdf`, `cv.md` (for pasting into
job portals), `report.md` (fit, gaps, tips, critic review), `offer.txt` and `run.json` (the full
graph state).

## LLM

Any LangChain chat model works through `init_chat_model`. In `.env`, set
`CV_MODEL="<provider>:<model>,<fallback>,…"`. The default is a chain of Gemini Flash models on the
free tier (key from [Google AI Studio](https://aistudio.google.com/apikey)). When a model is
overloaded or rate-limited, the call falls back to the next model, and a client-side rate limiter
(`CV_RPM`) keeps runs within free-tier quotas. The free tier allows about 20 requests per day per
model, and a run needs 4–8, so expect a few runs per day. Enabling billing on the key's project
removes that limit. The critic can use its own chain (`CV_CRITIC_MODEL`). For Gemini, the thinking level defaults to `low`
(`CV_THINKING`): on the matching step it's about 4× faster with the same results.

## Retrieval

`cv ingest` embeds the library locally with
[`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (CPU-friendly,
works for Polish and English) into a Chroma store in `<library>/.index/`.

- **Chunking:** each entry becomes an overview chunk (title, summary, tech) plus one chunk per
  `## section`, each prefixed with the entry name.
- **Hybrid scoring:** for each query, an entry's best chunk similarity is blended with an exact
  technology match (skill aliases count, e.g. `k8s` → Kubernetes). Scores are then averaged across
  queries, so entries that cover more requirements rank higher.
- **Staleness check:** the index stores a fingerprint of the library, and commands warn when you
  have edited the library since the last ingest.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```

## Roadmap

- [x] Library format, validation and `cv library`
- [x] Graph state and structured output schemas
- [x] `cv ingest` / `cv search`: hybrid retrieval over the library
- [x] Offer parsing and requirement extraction (`cv analyze`)
- [x] Requirement matching, coverage-driven project selection, human-in-the-loop approval, gap report
- [x] CV writer and critic loop with rule checks (page count, structure, ATS keywords)
- [x] Typst PDF rendering, Markdown CV and gap report
- [x] Run history: `cv list`, `cv show`, `cv render` (no LLM calls), `cv open`
