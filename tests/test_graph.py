"""End-to-end graph run with fake models and a fake index (no network, no embeddings)."""

from datetime import date
from pathlib import Path

from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from auto_cv_generator.graph import CVContext, CVState, build_graph
from auto_cv_generator.graph.builder import make_checkpointer
from auto_cv_generator.graph.nodes import format_entries
from auto_cv_generator.graph.schemas import Critique, CVDraft, MatchingResult, OfferAnalysis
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


def make_draft(project_ids, bullet="Built a RAG assistant with LangChain."):
    return CVDraft.model_validate(
        {
            "headline": "AI Engineer",
            "summary": "Engineer shipping LLM features.",
            "skills": [{"category": "AI", "items": ["LangChain"]}],
            # reversed + an unknown id: the writer node must normalise both
            "projects": [
                {"project_id": pid, "title": pid.upper(), "tech": ["Python"], "bullets": [bullet]}
                for pid in [*reversed(project_ids), "invented-project"]
            ],
            "experience": [
                {"experience_id": e.id, "position": e.position, "bullets": ["Did work."]}
                for e in LIB.experience
            ],
        }
    )


def critique(score, claims=()):
    return Critique(score=score, issues=[f"issue at {score}"], unsupported_claims=list(claims))


class FakeLLM:
    """Returns canned structured outputs per schema; a list is consumed one item per call."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.prompts = []

    def with_structured_output(self, schema):
        def respond(prompt_value):
            self.prompts.append(prompt_value.to_string())
            out = self.outputs[schema]
            return out.pop(0) if isinstance(out, list) else out

        return RunnableLambda(respond)


class FakeIndex:
    def __init__(self):
        self.queries = None

    def search(self, queries, k=None, kind=None):
        self.queries = queries
        ranked = ["rag-docs-assistant", "shop-api", "realtime-chat", "k8s-homelab", "invoice-ocr"]
        return [Hit(entry_id=p, kind="project", score=0.9 - 0.1 * i) for i, p in enumerate(ranked)]


def _run_until_interrupt(target_projects=2, critiques=None, output_root=Path("unused")):
    outputs = {
        OfferAnalysis: ANALYSIS,
        MatchingResult: MATCHING,
        CVDraft: make_draft(["rag-docs-assistant", "invoice-ocr"]),
        Critique: critiques or critique(9),
    }
    llm = FakeLLM(outputs)
    index = FakeIndex()
    ctx = CVContext(
        library=LIB,
        llms=(llm,),
        index=index,
        target_projects=target_projects,
        today=date(2026, 1, 1),
        output_root=output_root,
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


def test_resume_accept_keeps_selection(tmp_path):
    graph, config, ctx, *_ = _run_until_interrupt(target_projects=1, output_root=tmp_path)
    before = graph.get_state(config).values["selected"]
    ids = [p.project_id for p in before]
    graph.invoke(Command(resume=ids), config, context=ctx)
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert snapshot.values["selected"] == before


def test_resume_with_edit_replaces_selection(tmp_path):
    graph, config, ctx, *_ = _run_until_interrupt(output_root=tmp_path)
    graph.invoke(Command(resume=["invoice-ocr", "nope", "budget-app"]), config, context=ctx)
    state = CVState.model_validate(graph.get_state(config).values)
    assert [p.project_id for p in state.selected] == ["invoice-ocr", "budget-app"]
    assert state.selected[0].covers == ["AWS"]
    assert state.cv_fit(LIB) < state.library_fit  # LangChain project was dropped
    # the fake writer never includes budget-app: blocking check keeps the loop going
    assert not state.approved and state.iteration == 3
    assert any("budget-app" in i for i in state.critique.issues)


def test_format_entries_includes_skills_and_profile():
    text = format_entries(LIB, ["rag-docs-assistant", "nordwave-backend-intern"])
    assert "[rag-docs-assistant] project: DocsPilot" in text
    assert "[nordwave-backend-intern] experience: Backend Developer Intern at Nordwave" in text
    assert "[skills]" in text and "PostgreSQL" in text
    assert "English (C1)" in text


def _finish(critiques, tmp_path, max_iterations=3):
    graph, config, ctx, llm, *_ = _run_until_interrupt(critiques=critiques, output_root=tmp_path)
    ctx = CVContext(**{**ctx.__dict__, "max_iterations": max_iterations})
    ids = [p.project_id for p in CVState.model_validate(graph.get_state(config).values).selected]
    graph.invoke(Command(resume=ids), config, context=ctx)
    return CVState.model_validate(graph.get_state(config).values), llm


def test_critic_loop_rewrites_until_approved_and_renders(tmp_path):
    state, llm = _finish([critique(6), critique(9)], tmp_path)
    assert state.iteration == 2 and state.approved
    assert state.best_critique.score == 9
    # second draft request carries the previous draft and the feedback
    writer_prompts = [p for p in llm.prompts if "PROJECTS, in this order" in p]
    assert "REVIEWER FEEDBACK" not in writer_prompts[0]
    assert "issue at 6" in writer_prompts[1]
    # writer output normalised: approved order, invented project dropped
    assert [p.project_id for p in state.draft.projects] == ["rag-docs-assistant", "invoice-ocr"]
    out = state.output_dir
    assert out and out.parent == tmp_path and out.name.startswith("2026-01-01_acme")
    assert {f.name for f in out.iterdir()} == {
        "cv.pdf",
        "cv.md",
        "report.md",
        "offer.txt",
        "run.json",
    }
    assert (out / "cv.pdf").read_bytes().startswith(b"%PDF")
    assert "Critic review (9/10 after 2 draft(s))" in (out / "report.md").read_text()


def test_unsupported_claims_block_approval_and_best_draft_wins(tmp_path):
    crits = [critique(7), critique(9, claims=["10 years of Rust"]), critique(6)]
    state, _ = _finish(crits, tmp_path, max_iterations=3)
    assert state.iteration == 3 and not state.approved
    assert state.best_critique.score == 7  # 9 had a hallucination, so 7 ranks higher


def test_page_limit_is_a_blocking_check(tmp_path):
    long = " ".join(["Built"] + ["something"] * 23)
    graph, config, ctx, *_ = _run_until_interrupt(output_root=tmp_path)
    many = make_draft(["rag-docs-assistant", "invoice-ocr"], bullet=long)
    many.projects[0].bullets.extend([long] * 30)
    ctx.llms[0].outputs[CVDraft] = many
    ids = [p.project_id for p in CVState.model_validate(graph.get_state(config).values).selected]
    graph.invoke(Command(resume=ids), config, context=ctx)
    state = CVState.model_validate(graph.get_state(config).values)
    assert not state.approved  # critic said 9/10, but the CV is 2+ pages for a mid role
    assert any(i.startswith("Length:") for i in state.critique.issues)


def test_critic_outage_renders_unreviewed_draft(tmp_path):
    class Down:
        def with_structured_output(self, schema):
            def fail(_):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

            return RunnableLambda(fail)

    graph, config, ctx, *_ = _run_until_interrupt(output_root=tmp_path)
    ctx = CVContext(**{**ctx.__dict__, "critic_llms": (Down(),)})
    ids = [p.project_id for p in CVState.model_validate(graph.get_state(config).values).selected]
    graph.invoke(Command(resume=ids), config, context=ctx)
    state = CVState.model_validate(graph.get_state(config).values)
    assert state.review_failed and state.iteration == 1  # no pointless rewrites
    assert (state.output_dir / "cv.pdf").exists()
    assert "Review skipped" in (state.output_dir / "report.md").read_text()
