"""Wire the workflow nodes into a LangGraph `StateGraph`.

The graph is deliberately thin: `nodes` holds the work, `routing` holds every
decision, and this module only names the edges, guards exceptions and attaches
the SQLite checkpointer.

Guarding: a node that raises becomes ``{"error", "failed_node", "status"}``
instead of aborting the run, and every router sends that state to `fail`, which
records the error and closes the run. The best completed attempt is never lost.

Checkpointing: `SqliteSaver` at ``config.GRAPH_DB_PATH`` (or an explicit path),
one thread per run id, with the second half of every node's output written in
the same transaction. The serializer's allowlist is built from the Pydantic
contracts in `schemas.py`, so a checkpoint is read back as the typed models the
nodes expect instead of as plain dicts. That is what makes a resumed run — in
a new process — behave exactly like one that never stopped.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from .. import config
from .. import schemas as schemas_module
from ..errors import NeuralPilotError
from . import nodes, routing
from .context import RunContext
from .state import CHECKPOINT_TYPES, NPState

__all__ = [
    "NODE_NAMES",
    "build_graph",
    "checkpoint_allowlist",
    "open_checkpointer",
]

logger = logging.getLogger(__name__)

NODE_NAMES = (
    "receive_inputs",
    "extract_metadata",
    "understand",
    "clarify",
    "prepare",
    "retrieve_knowledge",
    "start_iteration",
    "plan",
    "verify_plan",
    "execute",
    "evaluate",
    "score",
    "record",
    "reflect",
    "decide",
    "finalize",
    "persist",
    "fail",
)


def checkpoint_allowlist() -> list[tuple[str, str]]:
    """Every Pydantic model the checkpointer may rebuild, as module/name pairs.

    Nested models each carry their own type in msgpack, so the whole
    `schemas.py` module is allowed rather than just `CHECKPOINT_TYPES`.
    """
    classes = set(CHECKPOINT_TYPES)
    classes.update(
        value
        for value in vars(schemas_module).values()
        if isinstance(value, type)
        and issubclass(value, BaseModel)
        and getattr(value, "__module__", "") == schemas_module.__name__
    )
    return sorted({(cls.__module__, cls.__name__) for cls in classes})


def open_checkpointer(path: str | Path | None = None) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Open (and create) the SQLite checkpoint store, one connection per graph."""
    database = Path(path) if path is not None else Path(config.GRAPH_DB_PATH)
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(database), check_same_thread=False)
    serde = JsonPlusSerializer(allowed_msgpack_modules=checkpoint_allowlist())
    saver = SqliteSaver(connection, serde=serde)
    saver.setup()
    return saver, connection


def build_graph(
    context: RunContext | None = None,
    *,
    checkpointer: Any | None = None,
    path: str | Path | None = None,
) -> Any:
    """Compile the orchestration graph with SQLite checkpoint persistence."""
    ctx = context or RunContext()
    if checkpointer is None:
        checkpointer, _connection = open_checkpointer(path)

    graph = StateGraph(NPState)
    handlers: dict[str, Callable[[NPState, RunContext], dict]] = {
        "receive_inputs": nodes.receive_inputs,
        "extract_metadata": nodes.extract_metadata,
        "understand": nodes.understand,
        "clarify": nodes.clarify,
        "prepare": nodes.prepare,
        "retrieve_knowledge": nodes.retrieve_knowledge,
        "start_iteration": nodes.start_iteration,
        "plan": nodes.plan,
        "verify_plan": nodes.verify_plan,
        "execute": nodes.execute,
        "evaluate": nodes.evaluate,
        "score": nodes.score,
        "record": nodes.record,
        "reflect": nodes.reflect,
        "decide": nodes.decide,
        "finalize": nodes.finalize,
        "persist": nodes.persist,
        "fail": nodes.fail,
    }
    for name, handler in handlers.items():
        graph.add_node(name, _bind(name, handler, ctx))

    # --- static setup ---------------------------------------------------------
    graph.add_edge(START, "receive_inputs")
    _route(graph, "receive_inputs", routing.after_receive_inputs, ("extract_metadata",))
    _route(graph, "extract_metadata", routing.after_extract_metadata, ("understand",))
    _route(graph, "prepare", routing.after_prepare, ("retrieve_knowledge",))
    _route(
        graph, "retrieve_knowledge", routing.after_retrieve_knowledge, ("start_iteration",)
    )
    _route(graph, "plan", routing.after_plan, ("verify_plan",))

    # --- clarification branch --------------------------------------------------
    _route(graph, "understand", routing.after_understand, ("clarify", "prepare"))
    _route(graph, "clarify", routing.after_clarify, ("prepare", "clarify"))

    # --- the iteration loop ----------------------------------------------------
    _route(
        graph,
        "start_iteration",
        routing.after_start_iteration,
        ("plan",),
        stop=True,
    )
    _route(
        graph,
        "verify_plan",
        routing.after_verify_plan,
        ("execute", "plan"),
        stop=True,
    )
    _route(
        graph,
        "execute",
        routing.after_execute,
        ("evaluate", "plan"),
        stop=True,
    )
    _route(graph, "evaluate", routing.after_evaluate, ("score",))
    _route(graph, "score", routing.after_score, ("record",))
    _route(graph, "record", routing.after_record, ("reflect",))
    _route(graph, "reflect", routing.after_reflect, ("decide",), stop=True)
    _route(
        graph,
        "decide",
        routing.after_decide,
        ("start_iteration",),
        stop=True,
    )

    # --- output ----------------------------------------------------------------
    _route(graph, "finalize", routing.after_finalize, ("persist",))
    _route(graph, "persist", routing.after_persist, ("end",))
    graph.add_edge("fail", END)

    return graph.compile(checkpointer=checkpointer)


def _route(
    graph: StateGraph,
    source: str,
    router: Callable[[dict], str],
    continuing: tuple[str, ...],
    *,
    stop: bool = False,
) -> None:
    """Attach a router, adding the shared ``fail`` (and optional stop) targets."""
    targets: dict[Hashable, str] = {name: name for name in continuing}
    targets["fail"] = "fail"
    if "end" in continuing:
        targets["end"] = END
    if stop:
        targets["finalize"] = "finalize"
        targets["fail"] = "fail"
    graph.add_conditional_edges(source, router, targets)


def _bind(
    name: str, handler: Callable[[NPState, RunContext], dict], context: RunContext
) -> Callable[..., dict]:
    """Give a node the context and turn an exception into a recorded failure."""

    def node(state: NPState) -> dict:
        try:
            return handler(state, context)
        except GraphBubbleUp:
            # `interrupt()` and the graph's own control flow must reach LangGraph.
            raise
        except Exception as exc:  # noqa: BLE001 - the run records it and stops
            return _failure(name, exc, state)

    node.__name__ = f"node_{name}"
    node.__doc__ = handler.__doc__
    return node


def _failure(name: str, exc: Exception, state: NPState) -> dict:
    if isinstance(exc, NeuralPilotError):
        message = exc.message
        details = dict(exc.details)
    else:
        message = f"{type(exc).__name__}: {exc}"
        details = {}
    logger.error(
        "node '%s' failed: %s",
        name,
        message,
        exc_info=not isinstance(exc, NeuralPilotError),
        extra={"run_id": state.get("run_id"), "node": name},
    )
    return {
        "error": message,
        "failed_node": name,
        "status": "failed",
        "execution_errors": [
            {
                "node": name,
                "iteration": int(state.get("iteration") or 0),
                "kind": "node",
                "error": message,
                "details": details,
            }
        ],
        "cancelled": bool(state.get("cancelled")),
    }
