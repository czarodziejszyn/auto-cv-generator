"""Vector index over the career library.

Each project / experience entry is split into chunks: one overview chunk (title, summary, tech)
and one chunk per `## section` of its description. Searching ranks *entries*, not chunks:
for every query an entry scores its best-matching chunk, and scores are averaged across
queries, so entries covering many requirements rise to the top.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from auto_cv_generator.library import Experience, Library, Project

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings

# Multilingual (Polish + English offers and descriptions), small enough for CPU.
# E5 models expect "query: " / "passage: " prefixes.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
COLLECTION = "library"
INDEX_DIRNAME = ".index"
_FINGERPRINT_FILE = "fingerprint"
_SECTION = re.compile(r"^## +(.+)$", re.MULTILINE)


def _quiet_hf() -> None:
    """Silence progress bars and hub/transformers chatter in the CLI."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("huggingface_hub", "transformers", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    # Once the model is cached, skip the hub round-trip (faster start, no auth warning).
    # Checked via the path, because huggingface_hub reads HF_HUB_OFFLINE at import time.
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    if (hub_cache / f"models--{EMBEDDING_MODEL.replace('/', '--')}" / "snapshots").is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


def default_embeddings() -> Embeddings:
    _quiet_hf()
    from langchain_huggingface import HuggingFaceEmbeddings
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )


def index_dir(library_root: Path) -> Path:
    return library_root / INDEX_DIRNAME


def fingerprint(lib: Library) -> str:
    """Changes whenever indexed content (or the embedding model) changes."""
    h = hashlib.sha256(EMBEDDING_MODEL.encode())
    for entry in [*lib.projects, *lib.experience]:
        h.update(entry.model_dump_json().encode())
    return h.hexdigest()[:16]


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, text) pairs; text before the first heading is 'Intro'."""
    parts = _SECTION.split(markdown)
    sections = [("Intro", parts[0].strip())] if parts[0].strip() else []
    sections += [(h.strip(), t.strip()) for h, t in zip(parts[1::2], parts[2::2], strict=True)]
    return [(h, t) for h, t in sections if t]


def build_documents(lib: Library) -> list[Document]:
    docs: list[Document] = []
    entries: list[Project | Experience] = [*lib.projects, *lib.experience]
    for entry in entries:
        if isinstance(entry, Project):
            kind, name, lead = "project", entry.title, entry.summary
        else:
            kind, name, lead = "experience", f"{entry.position} at {entry.company}", ""
        tech = ", ".join(entry.tech)
        meta = {"entry_id": entry.id, "kind": kind}

        overview = "\n".join(x for x in (name, lead, f"Technologies: {tech}" if tech else "") if x)
        docs.append(Document(page_content=overview, metadata={**meta, "section": "Overview"}))
        for heading, text in _split_sections(entry.description):
            # Prefix with the entry name so each chunk carries its context.
            content = f"{name} — {heading}\n{text}"
            docs.append(Document(page_content=content, metadata={**meta, "section": heading}))
    return docs


@dataclass
class Hit:
    entry_id: str
    kind: str
    score: float
    sections: list[str] = field(default_factory=list)


SEMANTIC_WEIGHT = 0.7
LEXICAL_WEIGHT = 0.3


def lexical_scores(query: str, lib: Library, kind: str | None = None) -> dict[str, float]:
    """Exact-term signal: 1.0 if the query names one of the entry's technologies, 0.5 if it
    appears in the text, else 0. Skill aliases count (e.g. 'Postgres' matches 'PostgreSQL')."""
    terms = {query}
    for skill in lib.skills:
        names = [skill.name, *skill.aliases]
        if any(n.casefold() == query.casefold() for n in names):
            terms.update(names)
    patterns = [re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.IGNORECASE) for t in terms]

    scores: dict[str, float] = {}
    entries: list[Project | Experience] = [*lib.projects, *lib.experience]
    for entry in entries:
        entry_kind = "project" if isinstance(entry, Project) else "experience"
        if kind and entry_kind != kind:
            continue
        if any(p.search(t) for p in patterns for t in entry.tech):
            scores[entry.id] = 1.0
        elif any(p.search(entry.model_dump_json()) for p in patterns):
            scores[entry.id] = 0.5
    return scores


def aggregate(
    per_query: list[list[tuple[Document, float]]],
    lexical: list[dict[str, float]] | None = None,
    kinds: dict[str, str] | None = None,
) -> list[Hit]:
    """Rank entries: per query, the best chunk score (blended with the lexical score if given);
    then average over queries, so entries covering more queries rank higher."""
    n = len(per_query)
    semantic: dict[str, list[float]] = defaultdict(lambda: [0.0] * n)
    kinds = dict(kinds or {})
    sections: dict[str, dict[str, float]] = defaultdict(dict)
    for qi, results in enumerate(per_query):
        for doc, score in results:
            eid = doc.metadata["entry_id"]
            kinds[eid] = doc.metadata["kind"]
            semantic[eid][qi] = max(semantic[eid][qi], score)
            sec = doc.metadata["section"]
            sections[eid][sec] = max(sections[eid].get(sec, 0.0), score)

    entry_ids = set(semantic) | {eid for lex in lexical or [] for eid in lex}
    hits = []
    for eid in entry_ids:
        sem = semantic[eid]
        if lexical is None:
            per_q = sem
        else:
            per_q = [
                SEMANTIC_WEIGHT * sem[qi] + LEXICAL_WEIGHT * lexical[qi].get(eid, 0.0)
                for qi in range(n)
            ]
        secs = sections[eid]
        hits.append(
            Hit(
                entry_id=eid,
                kind=kinds[eid],
                score=sum(per_q) / n,
                sections=sorted(secs, key=secs.__getitem__, reverse=True),
            )
        )
    return sorted(hits, key=lambda h: h.score, reverse=True)


class LibraryIndex:
    def __init__(self, lib: Library, library_root: Path, embeddings: Embeddings | None = None):
        from langchain_chroma import Chroma

        self.lib = lib
        self.path = index_dir(library_root)
        self.store = Chroma(
            collection_name=COLLECTION,
            embedding_function=embeddings or default_embeddings(),
            persist_directory=str(self.path),
            collection_metadata={"hnsw:space": "cosine"},
        )

    @classmethod
    def build(
        cls, lib: Library, library_root: Path, embeddings: Embeddings | None = None
    ) -> tuple[LibraryIndex, int]:
        """(Re)build the index from scratch. Returns the index and number of chunks."""
        index = cls(lib, library_root, embeddings)
        # Reset via the client: Chroma caches clients per path, so deleting files is unsafe.
        index.store.reset_collection()
        docs = build_documents(lib)
        index.store.add_documents(docs)
        (index.path / _FINGERPRINT_FILE).write_text(fingerprint(lib))
        return index, len(docs)

    @staticmethod
    def is_current(lib: Library, library_root: Path) -> bool:
        fp = index_dir(library_root) / _FINGERPRINT_FILE
        return fp.exists() and fp.read_text() == fingerprint(lib)

    def search(
        self, queries: list[str], k: int | None = None, kind: str | None = None
    ) -> list[Hit]:
        """Hybrid search: vector similarity over chunks + exact technology matches.

        By default every chunk is scored (k = collection size): a personal library is small,
        and an entry missing from the top-k would otherwise get a semantic score of 0."""
        flt = {"kind": kind} if kind else None
        k = k or max(1, len(self.store.get(include=[])["ids"]))
        per_query = [
            self.store.similarity_search_with_relevance_scores(q, k=k, filter=flt) for q in queries
        ]
        lexical = [lexical_scores(q, self.lib, kind) for q in queries]
        kinds = {p.id: "project" for p in self.lib.projects}
        kinds |= {e.id: "experience" for e in self.lib.experience}
        return aggregate(per_query, lexical, kinds)
