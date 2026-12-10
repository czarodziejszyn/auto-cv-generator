"""End-to-end graph run with fake models and a fake index (no network, no embeddings)."""

from datetime import date
from pathlib import Path

from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from auto_cv_generator.graph import CVContext, CVState, build_graph
from auto_cv_generator.graph.builder import make_checkpointer
from auto_cv_generator.graph.nodes import format_entries
from auto_cv_generator.graph.schemas import MatchingResult, OfferAnalysis
from auto_cv_generator.library import load_library
from auto_cv_generator.retrieval import Hit

LIB = load_library(Path(__file__).parents[1] / "examples" / "library")

ANALYSIS = OfferAnalysis(
    company="Acme",
    role="AI Engineer",
    seniority="mid",
    language="en",
    requirements=[
        {"name": "LangChain", "importance": "must_have", "category": "technology"},
        {"name": "Kafka", "importance": "must_have", "category": "technology"},
        {"name": "AWS", "importance": "must_have", "category": "technology"},
        {"name": "Rust", "importance": "nice_to_have", "category": "technology"},
        {"name": "English", "importance": "must_have", "category": "language"},
    ],
    keywords=["LangChain"],
)

MATCHING = MatchingResult.model_validate(
    {
        "assessments": [
            {
                "requirement_id": "R1",
                "evidence": [{"entry_id": "rag-docs-assistant", "strength": "strong", "why": "-"}],
            },
            {
                "requirement_id": "r2",  # tolerate case differences
                "evidence": [
                    {"entry_id": "nordwave-backend-intern", "strength": "strong", "why": "-"}
                ],
            },
            {
                "requirement_id": "R3",
                "evidence": [
                    {"entry_id": "invoice-ocr", "strength": "strong", "why": "-"},
                    {"entry_id": "made-up-project", "strength": "strong", "why": "-"},
                ],
            },
            # R4 (Rust) omitted by the model -> treated as missing
            {
                "requirement_id": "R5",
                "evidence": [{"entry_id": "profile", "strength": "strong", "why": "C1"}],
            },
        ]
    }
)


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = outputs
        self.prompts = []

    def with_structured_output(self, schema):
        def respond(prompt_value):
            self.prompts.append(prompt_value.to_string())
            return self.outputs[schema]

        return RunnableLambda(respond)


class FakeIndex:
    def __init__(self):
        self.queries = None

    def search(self, queries, k=None, kind=None):
        self.queries = queries
        ranked = ["rag-docs-assistant", "shop-api", "realtime-chat", "k8s-homelab", "invoice-ocr"]
        return [Hit(entry_id=p, kind="project", score=0.9 - 0.1 * i) for i, p in enumerate(ranked)]


def _run_until_interrupt(target_projects=2):
    llm = FakeLLM({OfferAnalysis: ANALYSIS, MatchingResult: MATCHING})
    index = FakeIndex()
    ctx = CVContext(
        library=LIB,
        llms=(llm,),
        index=index,
        target_projects=target_projects,
        today=date(2026, 1, 1),
    )
    graph = build_graph(checkpointer=make_checkpointer())
    config = {"configurable": {"thread_id": "t1"}}
    result = graph.invoke({"offer_text": "We need an AI engineer"}, config, context=ctx)
    return graph, config, ctx, llm, index, result


def test_runs_until_human_approval():
    graph, config, _, llm, index, result = _run_until_interrupt()

    assert "__interrupt__" in result
    assert graph.get_state(config).next == ("approve_selection",)
    assert "English" not in index.queries  # language requirements not searched

    state = CVState.model_validate(graph.get_state(config).values)
    by_name = {m.requirement.name: m for m in state.matches}
    assert by_name["Rust"].status == "missing"
    assert [e.entry_id for e in by_name["AWS"].evidence] == ["invoice-ocr"]  # made-up ID dropped
    # target=2: rag-docs-assistant covers LangChain, invoice-ocr covers AWS (coverage gain
    # beats shop-api's higher relevance). Kafka is covered by experience (always shown).
    picks = [(p.project_id, p.for_coverage) for p in state.selected]
    assert picks == [("rag-docs-assistant", False), ("invoice-ocr", False)]
    assert "[profile]" in llm.prompts[1] and "today is 2026-01-01" in llm.prompts[1]


def test_adds_projects_beyond_target_to_close_gaps():
    graph, config, *_ = _run_until_interrupt(target_projects=1)
    state = CVState.model_validate(graph.get_state(config).values)
    picks = [(p.project_id, p.for_coverage) for p in state.selected]
    assert picks == [("rag-docs-assistant", False), ("invoice-ocr", True)]


def test_resume_accept_keeps_selection():
    graph, config, ctx, *_ = _run_until_interrupt(target_projects=1)
    before = graph.get_state(config).values["selected"]
    ids = [p.project_id for p in before]
    graph.invoke(Command(resume=ids), config, context=ctx)
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert snapshot.values["selected"] == before


def test_resume_with_edit_replaces_selection():
    graph, config, ctx, *_ = _run_until_interrupt()
    graph.invoke(Command(resume=["invoice-ocr", "nope", "budget-app"]), config, context=ctx)
    state = CVState.model_validate(graph.get_state(config).values)
    assert [p.project_id for p in state.selected] == ["invoice-ocr", "budget-app"]
    assert state.selected[0].covers == ["AWS"]
    assert state.cv_fit(LIB) < state.library_fit  # LangChain project was dropped


def test_format_entries_includes_skills_and_profile():
    text = format_entries(LIB, ["rag-docs-assistant", "nordwave-backend-intern"])
    assert "[rag-docs-assistant] project: DocsPilot" in text
    assert "[nordwave-backend-intern] experience: Backend Developer Intern at Nordwave" in text
    assert "[skills]" in text and "PostgreSQL" in text
    assert "English (C1)" in text
