from datetime import date
from pathlib import Path

from auto_cv_generator.graph.checks import check_draft
from auto_cv_generator.graph.schemas import CVDraft, OfferAnalysis
from auto_cv_generator.library import load_library
from auto_cv_generator.render import (
    DEFAULT_CONSENT_PL,
    build_document,
    document_markdown,
    format_period,
    output_dir_for,
    render_pdf,
)

LIB = load_library(Path(__file__).parents[1] / "examples" / "library")

DRAFT = CVDraft.model_validate(
    {
        "headline": "Inżynier AI",
        "summary": "Buduje systemy RAG.",
        "skills": [
            {"category": "AI", "items": ["LangChain", "RAG"]},
            {"category": "X", "items": []},
        ],
        "projects": [
            {
                "project_id": "rag-docs-assistant",
                "title": "DocsPilot — asystent RAG",
                "tech": ["LangChain"],
                "bullets": ["Zbudował asystenta RAG z LangChain."],
            }
        ],
        "experience": [
            {
                "experience_id": "nordwave-backend-intern",
                "position": "Stażysta Backend",
                "location": "Kraków (hybrydowo)",
                "bullets": ["Zbudował serwis FastAPI publikujący zdarzenia do Kafka."],
            }
        ],
        "education": [{"index": 0, "degree": "Inżynier, Informatyka", "notes": []}],
        "languages": ["polski (ojczysty)", "angielski (C1)"],
    }
)


def test_format_period():
    assert format_period("2025-03", "present", "pl") == "03.2025 – obecnie"
    assert format_period("2022", "2024-06", "en") == "2022 – 06.2024"
    assert format_period(None, None, "en") == ""


def test_build_document_uses_localized_fields_and_library_facts():
    doc = build_document(DRAFT, LIB, ["rag-docs-assistant"], "pl")
    assert doc["labels"]["experience"] == "Doświadczenie"
    assert doc["consent"] == DEFAULT_CONSENT_PL
    assert [g["category"] for g in doc["skills"]] == ["AI"]  # empty group dropped

    nordwave = next(e for e in doc["experience"] if e["company"] == "Nordwave Logistics")
    assert nordwave["position"] == "Stażysta Backend"
    assert nordwave["period"] == "07.2025 – 10.2025"  # dates from library, not LLM
    helio = next(e for e in doc["experience"] if e["company"] == "Helio Analytics")
    assert helio["bullets"] == [] and helio["position"] == "Junior Data Analyst (part-time)"
    assert doc["experience"][0]["company"] == "Nordwave Logistics"  # newest first

    (project,) = doc["projects"]
    assert project["title"] == "DocsPilot — asystent RAG"
    assert project["links"][0]["url"].startswith("https://github.com/")
    assert doc["education"][0]["institution"] == "AGH University of Krakow"
    assert doc["languages"] == ["polski (ojczysty)", "angielski (C1)"]


def test_education_notes_fall_back_to_source_when_counts_differ():
    invented = DRAFT.model_copy(
        update={"education": [DRAFT.education[0].model_copy(update={"notes": ["Studia w toku"]})]}
    )
    doc = build_document(invented, LIB, [], "pl")
    # source has 1 note (thesis), draft has 1 -> accepted; with 2 notes -> source kept
    assert doc["education"][0]["notes"] == ["Studia w toku"]
    two = invented.model_copy(
        update={"education": [invented.education[0].model_copy(update={"notes": ["a", "b"]})]}
    )
    assert build_document(two, LIB, [], "pl")["education"][0]["notes"][0].startswith("Thesis")


def test_english_cv_has_no_consent_by_default():
    assert build_document(DRAFT, LIB, [], "en")["consent"] is None


def test_markdown_and_pdf(tmp_path: Path):
    doc = build_document(DRAFT, LIB, ["rag-docs-assistant"], "pl")
    md = document_markdown(doc)
    assert md.startswith("# Alex Novak")
    assert "## Projekty" in md and "Zbudował asystenta RAG" in md
    render_pdf(doc, tmp_path / "cv.pdf")
    assert (tmp_path / "cv.pdf").read_bytes().startswith(b"%PDF")


def test_text_cannot_inject_typst_markup(tmp_path: Path):
    evil = DRAFT.model_copy(update={"summary": '#panic("boom") $x$ *bold* <label> @ref'})
    render_pdf(build_document(evil, LIB, [], "en"), tmp_path / "cv.pdf")  # must not raise


def test_output_dir_is_unique(tmp_path: Path):
    first = output_dir_for(tmp_path, "Acme Sp. z o.o.", "Dev", date(2026, 1, 2))
    assert first.name == "2026-01-02_acme-sp-z-o-o"
    first.mkdir()
    assert output_dir_for(tmp_path, "Acme Sp. z o.o.", "Dev", date(2026, 1, 2)).name.endswith("-2")


def test_check_draft_blocking_and_advisory():
    analysis = OfferAnalysis(
        role="Dev",
        seniority="mid",
        language="en",
        requirements=[],
        # pgvector: in library, not in CV -> suggested; Kafka: in CV; Rust: not in library
        keywords=["pgvector", "Kafka", "Rust"],
    )
    long_bullet = " ".join(["word"] * 40)
    draft = DRAFT.model_copy(
        update={
            "projects": [DRAFT.projects[0].model_copy(update={"bullets": [long_bullet]})],
        }
    )
    blocking, advisory = check_draft(draft, analysis, LIB, ["rag-docs-assistant", "invoice-ocr"])
    assert any("invoice-ocr" in b for b in blocking)
    assert any("helio-data-analyst" in b for b in blocking)
    assert any("too long" in a for a in advisory)
    kw = next(a for a in advisory if "ATS keywords" in a)
    assert "pgvector" in kw and "Rust" not in kw and "Kafka" not in kw
