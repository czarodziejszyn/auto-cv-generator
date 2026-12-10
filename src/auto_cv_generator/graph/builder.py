import inspect
from enum import Enum

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from . import nodes, schemas, state
from .state import CVContext, CVState

LINEAR_STEPS = [
    ("parse_offer", nodes.parse_offer),
    ("retrieve", nodes.retrieve),
    ("match_requirements", nodes.match_requirements),
    ("select_projects", nodes.select_projects),
    ("approve_selection", nodes.approve_selection),
    ("write_cv", nodes.write_cv),
    ("critic", nodes.critic),
]


def _state_types() -> list[tuple[str, str]]:
    """Our Pydantic models and enums that may appear inside checkpoints."""
    return [
        (module.__name__, name)
        for module in (schemas, state)
        for name, obj in inspect.getmembers(module, inspect.isclass)
        if obj.__module__ == module.__name__ and issubclass(obj, BaseModel | Enum)
    ]


def make_checkpointer() -> InMemorySaver:
    """In-memory checkpointer that explicitly allows our state types to be deserialized."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_state_types()))


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """parse_offer → retrieve → match_requirements → select_projects → approve_selection
    → write_cv → critic ⟲ (back to write_cv until approved or out of attempts) → render"""
    graph = StateGraph(CVState, context_schema=CVContext)
    previous = START
    for name, fn in LINEAR_STEPS:
        graph.add_node(name, fn)
        graph.add_edge(previous, name)
        previous = name
    graph.add_node("render", nodes.render)
    graph.add_conditional_edges("critic", nodes.review_route, ["write_cv", "render"])
    graph.add_edge("render", END)
    # A checkpointer is required for interrupt() (human approval) to pause and resume.
    return graph.compile(checkpointer=checkpointer)
