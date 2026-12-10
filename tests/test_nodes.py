from langchain_core.runnables import RunnableLambda

from auto_cv_generator.graph.nodes import analyze_offer
from auto_cv_generator.graph.schemas import OfferAnalysis

ANALYSIS = {
    "company": "Acme",
    "role": "Python Developer",
    "seniority": "mid",
    "language": "en",
    "requirements": [
        {"name": "Python", "importance": "must_have", "category": "technology"},
        {"name": "AWS", "importance": "nice_to_have", "category": "technology"},
    ],
    "keywords": ["Python", "AWS"],
}


class FakeStructuredLLM:
    """Stands in for a chat model: records the prompt and returns a canned structured output."""

    def __init__(self, output):
        self.output = output
        self.prompts = []

    def with_structured_output(self, schema):
        self.schema = schema

        def respond(prompt_value):
            self.prompts.append(prompt_value.to_string())
            return self.output

        return RunnableLambda(respond)


def test_analyze_offer_passes_offer_and_returns_model():
    llm = FakeStructuredLLM(OfferAnalysis.model_validate(ANALYSIS))
    result = analyze_offer([llm], "  We need a Python dev  ")
    assert llm.schema is OfferAnalysis
    assert "We need a Python dev" in llm.prompts[0]
    assert result.requirements[0].name == "Python"


def test_analyze_offer_accepts_dict_output():
    result = analyze_offer([FakeStructuredLLM(ANALYSIS)], "offer")
    assert isinstance(result, OfferAnalysis)
    assert result.company == "Acme"


def test_falls_back_to_next_model_on_error():
    class Overloaded(FakeStructuredLLM):
        def with_structured_output(self, schema):
            def fail(_):
                raise RuntimeError("503 UNAVAILABLE")

            return RunnableLambda(fail)

    backup = FakeStructuredLLM(ANALYSIS)
    result = analyze_offer([Overloaded(None), backup], "offer")
    assert result.role == "Python Developer"
    assert len(backup.prompts) == 1
