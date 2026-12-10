from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from . import nodes
from .state import CVContext, CVState

STEPS = [
    ("parse_offer", nodes.parse_offer),
    ("retrieve", nodes.retrieve),
    ("match_requirements", nodes.match_requirements),
    ("select_projects", nodes.select_projects),
    ("approve_selection", nodes.approve_selection),
]


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """parse_offer → retrieve → match_requirements → select_projects → approve_selection"""
    graph = StateGraph(CVState, context_schema=CVContext)
    previous = START
    for name, fn in STEPS:
        graph.add_node(name, fn)
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    # A checkpointer is required for interrupt() (human approval) to pause and resume.
    return graph.compile(checkpointer=checkpointer)
