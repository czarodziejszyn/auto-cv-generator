# Auto CV Generator

A terminal app that tailors your CV to a job offer. Paste an offer, and an agentic
**LangGraph** pipeline picks your most relevant projects from a personal career library
(**RAG** over a vector store), writes a CV, refines it in an **LLM critic loop**, and reports
which requirements you don't meet yet.

> **Status:** work in progress. Offer analysis, retrieval, requirement matching, project selection
> with human approval and the gap report work end to end. CV writing and PDF rendering are next
> (see [Roadmap](#roadmap)).

## How it works

```mermaid
flowchart LR
    A[parse_offer<br/>LLM] --> B[retrieve<br/>hybrid RAG]
    B --> C[match_requirements<br/>LLM]
    C --> D[select_projects<br/>set cover]
    D --> E{{approve_selection<br/>human-in-the-loop}}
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
uv run cv ingest                                       # build the search index
uv run cv search LangChain AWS                         # see which entries match
cp .env.example .env                                   # add a free Gemini API key
uv run cv generate -l examples/library -f examples/offers/ai-engineer-en.txt
```

`cv generate` without `-f` lets you paste the offer, and `--yes` skips the approval prompt.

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

## LLM

Any LangChain chat model works through `init_chat_model`. In `.env`, set
`CV_MODEL="<provider>:<model>,<fallback>,…"`. The default is a chain of Gemini Flash models on the
free tier (key from [Google AI Studio](https://aistudio.google.com/apikey)). When a model is
overloaded or rate-limited, the call falls back to the next model, and a client-side rate limiter
(`CV_RPM`) keeps runs within free-tier quotas. For Gemini, the thinking level defaults to `low`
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
- [ ] CV writer and critic loop
- [ ] PDF rendering, gap report and run history
