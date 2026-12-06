"""LangGraph orchestration: state, nodes, pure routers, decisions, checkpoints.

Modules:

- ``state.py``      ``NPState`` (serialisable primitives, dicts and Pydantic models)
                    plus the checkpointer allowlist and ``plan_reset``.
- ``context.py``    ``RunContext``: the live objects a node needs, never checkpointed
                    (LLM caller, stores, resources, execution engine, cancellation).
- ``resources.py``  datasets, cached by path and re-read on resume.
- ``plans.py``      plan signatures (duplicate prevention), summaries and the
                    deterministic fallback plan.
- ``nodes.py``      one function per workflow step: receive_inputs, extract_metadata,
                    understand, clarify, prepare, retrieve_knowledge, start_iteration,
                    plan, verify_plan, execute, evaluate, score, record, reflect,
                    decide, finalize, persist, fail.
- ``routing.py``    every conditional edge, as a pure function of state.
- ``decision.py``   the deterministic decision guardrails.
- ``report.py``     the persisted final report of the best attempt.
- ``build.py``      node wiring, error guarding and the SQLite checkpointer.

Graph checkpoints live in ``runs/graph.sqlite3`` with one thread per run id.
"""

from __future__ import annotations

from .build import NODE_NAMES, build_graph, checkpoint_allowlist, open_checkpointer
from .context import RunContext
from .state import CHECKPOINT_TYPES, NPState, plan_reset

__all__ = [
    "CHECKPOINT_TYPES",
    "NODE_NAMES",
    "NPState",
    "RunContext",
    "build_graph",
    "checkpoint_allowlist",
    "open_checkpointer",
    "plan_reset",
]
