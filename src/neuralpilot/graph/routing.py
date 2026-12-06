"""Conditional routing for the orchestration graph.

Every router is a pure function of the state: no LLM, no data, no mutation. The
editor's conditional edges call one of these after each node, which is what
makes retries (plan → verify), clarification loops and refinement/replanning
explicit instead of hidden inside a node.

The first thing every router checks is a failure. `graph.build` turns an
unexpected exception in a node into ``{"error", "failed_node"}``, so a router
sends any state carrying one to ``fail``. A stop request (cancellation, budget,
iteration cap) finalizes the best completed attempt when there is one and fails
the run when there is not.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import config

__all__ = [
    "after_clarify",
    "after_decide",
    "after_evaluate",
    "after_execute",
    "after_extract_metadata",
    "after_finalize",
    "after_plan",
    "after_persist",
    "after_prepare",
    "after_receive_inputs",
    "after_record",
    "after_reflect",
    "after_retrieve_knowledge",
    "after_score",
    "after_start_iteration",
    "after_understand",
    "after_verify_plan",
    "recursion_limit",
]


def _failed(state: Mapping[str, Any]) -> bool:
    return bool(state.get("error")) or state.get("status") == "failed"


def _stopped(state: Mapping[str, Any]) -> bool:
    return bool(state.get("cancelled")) or bool(state.get("stop_requested"))


def _stop_route(state: Mapping[str, Any]) -> str:
    """Finalize when a completed attempt exists, otherwise fail."""
    return "finalize" if state.get("best") is not None else "fail"


def _ok(state: Mapping[str, Any], next_node: str) -> str:
    if _failed(state):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    return next_node


def after_receive_inputs(state: Mapping[str, Any]) -> str:
    return _ok(state, "extract_metadata")


def after_extract_metadata(state: Mapping[str, Any]) -> str:
    return _ok(state, "understand")


def after_understand(state: Mapping[str, Any]) -> str:
    if _failed(state):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    if state.get("status") == "awaiting_clarification":
        return "clarify"
    return "prepare"


def after_clarify(state: Mapping[str, Any]) -> str:
    if _failed(state) or state.get("clarification_failed"):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    if state.get("status") == "awaiting_clarification":
        return "clarify"
    return "prepare"


def after_prepare(state: Mapping[str, Any]) -> str:
    return _ok(state, "retrieve_knowledge")


def after_retrieve_knowledge(state: Mapping[str, Any]) -> str:
    return _ok(state, "start_iteration")


def after_start_iteration(state: Mapping[str, Any]) -> str:
    if _failed(state):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    return "plan"


def after_plan(state: Mapping[str, Any]) -> str:
    return "fail" if _failed(state) else "verify_plan"


def after_verify_plan(state: Mapping[str, Any]) -> str:
    """Execute a verified plan, retry planning, or stop when retries run out."""
    if _failed(state):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    if state.get("plan") is not None:
        return "execute"
    if state.get("plan_source") == "deterministic_fallback":
        # The fallback itself did not verify: there is nothing left to try.
        return _stop_route(state)
    # Retries are counted by the plan node; when they run out it builds the
    # deterministic fallback on the next visit, and this router sees it as the
    # fallback source above.
    return "plan"


def after_execute(state: Mapping[str, Any]) -> str:
    if _failed(state):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    if state.get("execution_failure"):
        if int(state.get("plan_attempt") or 0) < config.MAX_PLAN_ATTEMPTS:
            return "plan"
        return _stop_route(state)
    if state.get("last_attempt_result") is None:
        return "fail"
    return "evaluate"


def after_evaluate(state: Mapping[str, Any]) -> str:
    return "fail" if _failed(state) else "score"


def after_score(state: Mapping[str, Any]) -> str:
    return "fail" if _failed(state) else "record"


def after_record(state: Mapping[str, Any]) -> str:
    return "fail" if _failed(state) else "reflect"


def after_reflect(state: Mapping[str, Any]) -> str:
    if _failed(state):
        return "fail"
    if _stopped(state):
        return _stop_route(state)
    return "decide"


def after_decide(state: Mapping[str, Any]) -> str:
    """Continue with another iteration, or finalize the best attempt."""
    if _failed(state):
        return "fail"
    decision = state.get("decision")
    if decision is None:
        return "fail"
    if _stopped(state) or decision.decision in ("accept", "stop"):
        return _stop_route(state)
    return "start_iteration"


def after_finalize(state: Mapping[str, Any]) -> str:
    return "fail" if _failed(state) or not state.get("final_report") else "persist"


def after_persist(state: Mapping[str, Any]) -> str:
    return "fail" if _failed(state) else "end"


def recursion_limit(max_iterations: int | None = None) -> int:
    """A hard upper bound on graph steps, so a routing bug cannot loop forever.

    Each iteration runs ten nodes, and a plan retry adds two more per attempt.
    The bound covers every iteration plus setup, finalization and slack.
    """
    iterations = max(1, int(max_iterations or config.MAX_ITERATIONS))
    per_iteration = 10 + 2 * config.MAX_PLAN_ATTEMPTS
    return 16 + iterations * per_iteration
