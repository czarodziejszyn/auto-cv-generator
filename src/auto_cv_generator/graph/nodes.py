"""Graph nodes. Each node is a thin wrapper around a plain function that takes its
dependencies explicitly, so the logic can be used and tested outside the graph."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.runtime import Runtime

from auto_cv_generator.llm import structured

from .prompts import PARSE_OFFER
from .schemas import OfferAnalysis
from .state import CVContext, CVState


def analyze_offer(llms: Sequence[BaseChatModel], offer_text: str) -> OfferAnalysis:
    chain = PARSE_OFFER | structured(llms, OfferAnalysis)
    result = chain.invoke({"offer": offer_text.strip()})
    if not isinstance(result, OfferAnalysis):  # some providers return dicts
        result = OfferAnalysis.model_validate(result)
    return result


def parse_offer(state: CVState, runtime: Runtime[CVContext]) -> dict[str, Any]:
    return {"analysis": analyze_offer(runtime.context.llms, state.offer_text)}
