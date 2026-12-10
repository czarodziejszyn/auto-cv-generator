from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from auto_cv_generator.library import load_library
from auto_cv_generator.retrieval import (
    LEXICAL_WEIGHT,
    SEMANTIC_WEIGHT,
    LibraryIndex,
    _split_sections,
    aggregate,
    build_documents,
    lexical_scores,
)

DEMO = Path(__file__).parents[1] / "examples" / "library"


def _doc(entry_id: str, section: str = "Overview") -> Document:
    return Document(
        page_content="x", metadata={"entry_id": entry_id, "kind": "project", "section": section}
    )


def test_split_sections():
    md = "intro text\n## First\nA\n## Second\nB\n## Empty\n"
    assert _split_sections(md) == [("Intro", "intro text"), ("First", "A"), ("Second", "B")]


def test_build_documents_covers_every_entry():
    lib = load_library(DEMO)
    docs = build_documents(lib)
    ids = {d.metadata["entry_id"] for d in docs}
    assert ids == {p.id for p in lib.projects} | {e.id for e in lib.experience}
    rag = [d for d in docs if d.metadata["entry_id"] == "rag-docs-assistant"]
    assert rag[0].metadata["section"] == "Overview"
    assert "LangChain" in rag[0].page_content
    assert all(d.page_content.startswith("DocsPilot") for d in rag)


def test_aggregate_rewards_coverage_across_queries():
    per_query = [
        [(_doc("a", "S1"), 0.9), (_doc("b"), 0.7), (_doc("a", "S2"), 0.5)],  # query 1
        [(_doc("b"), 0.8)],  # query 2: "a" has no match
    ]
    hits = aggregate(per_query)
    assert [h.entry_id for h in hits] == ["b", "a"]  # b: (0.7+0.8)/2 > a: 0.9/2
    assert hits[1].sections == ["S1", "S2"]
    assert hits[0].score == pytest.approx(0.75)


def test_lexical_scores_tech_text_and_aliases():
    lib = load_library(DEMO)
    scores = lexical_scores("kafka", lib)
    assert scores["nordwave-backend-intern"] == 1.0  # in tech list (case-insensitive)
    assert "budget-app" not in scores
    assert lexical_scores("Huddle", lib) == {"realtime-chat": 0.5}  # text only
    # "k8s" is an alias of Kubernetes in skills.yaml
    assert lexical_scores("k8s", lib)["k8s-homelab"] == 1.0
    assert "realtime-chat" not in lexical_scores("Go", lib)  # no match inside "Google"/"good"


def test_aggregate_blends_lexical_and_adds_lexical_only_entries():
    per_query = [[(_doc("a"), 0.8)]]
    hits = aggregate(per_query, lexical=[{"b": 1.0}], kinds={"b": "project"})
    by_id = {h.entry_id: h.score for h in hits}
    assert by_id["a"] == pytest.approx(SEMANTIC_WEIGHT * 0.8)
    assert by_id["b"] == pytest.approx(LEXICAL_WEIGHT * 1.0)


def test_build_and_search_with_fake_embeddings(tmp_path: Path):
    lib = load_library(DEMO)
    emb = DeterministicFakeEmbedding(size=32)
    index, n_chunks = LibraryIndex.build(lib, tmp_path, embeddings=emb)
    assert n_chunks == len(build_documents(lib))
    assert LibraryIndex.is_current(lib, tmp_path)

    hits = index.search(["Python backend"], k=5, kind="project")
    assert hits and all(h.kind == "project" for h in hits)

    hits = index.search(["Flutter"], k=3)
    assert hits[0].entry_id == "budget-app"  # lexical signal wins over fake embeddings

    # rebuild replaces rather than duplicates
    index, _ = LibraryIndex.build(lib, tmp_path, embeddings=emb)
    assert len(index.store.get()["ids"]) == n_chunks
