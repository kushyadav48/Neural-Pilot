"""Deterministic decision guardrails applied after the Decision Agent.

The Decision Agent (`agents.decision_agent`) is already a rule table, so the
guardrails here are the orchestrator's own invariants over the *graph state*,
not a second opinion about scores. They exist so a bug in a transcript (or a
future LLM-backed decision step) cannot:

- accept a run that has no completed attempt, or an infeasible best attempt;
- refine without a reflected proposal, or refine an iteration that never ran;
- continue past the iteration cap, the wall-clock budget or a cancellation;
- replan forever with no measurable candidate.

Each guard returns a `DecisionOutput` with the new outcome and the reason, and
every change it makes is visible in `rationale`. `should_continue` is the single
place that turns an outcome into "another iteration" or "finalize".
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import config
from ..schemas import DecisionOutput, ReflectionOutput

__all__ = ["guard_decision", "proposal_present", "should_continue"]

_CONTINUE = ("refine", "replan")


def proposal_present(reflection: ReflectionOutput | None) -> bool:
    """Whether a checked reflection asks for a concrete, actionable change."""
    if reflection is None:
        return False
    return reflection.proposed_action != "none" and bool(reflection.suggestions)


def guard_decision(
    decision: DecisionOutput, *, state: Mapping[str, Any]
) -> DecisionOutput:
    """Apply the orchestration invariants to ``decision``."""
    iteration = int(state.get("iteration") or 0)
    max_iterations = int(state.get("max_iterations") or config.MAX_ITERATIONS)
    best = state.get("best")
    reflection = state.get("reflection")
    stop_reason = str(state.get("stop_requested") or "")

    if state.get("cancelled") or stop_reason == "cancelled":
        return _forced(decision, "the run was cancelled by the user")
    if stop_reason == "budget":
        return _forced(decision, "the run's compute budget is exhausted")
    if stop_reason == "iteration_cap" or iteration >= max_iterations:
        return _forced(
            decision,
            f"iteration {iteration} reached the cap of {max_iterations}, so the run stops",
        )

    if decision.decision == "accept":
        if best is None:
            return _forced(decision, "there is no completed attempt to accept")
        if not best.validation.feasible:
            return _change(
                decision,
                "replan",
                "the best attempt violates a hard constraint, so it cannot be accepted",
            )
        return decision

    if decision.decision in _CONTINUE:
        if best is None and state.get("attempts"):
            return _forced(decision, "no completed attempt is available to improve")
        if decision.decision == "refine":
            if not proposal_present(reflection):
                return _change(
                    decision,
                    "replan",
                    "no checked reflection proposed a change, so the pipeline is re-planned",
                )
            if state.get("plan") is None:
                return _change(
                    decision,
                    "replan",
                    "there is no executed plan to refine, so the pipeline is re-planned",
                )
        if iteration >= max_iterations:  # pragma: no cover - guarded above
            return _forced(decision, f"iteration {iteration} reached the cap")
        return decision

    return decision


def should_continue(decision: DecisionOutput | None) -> bool:
    """Whether the run measures another iteration after this decision."""
    return decision is not None and decision.decision in _CONTINUE


def _forced(decision: DecisionOutput, rationale: str) -> DecisionOutput:
    return DecisionOutput(decision="stop", rationale=rationale, forced=True)


def _change(decision: DecisionOutput, outcome: str, rationale: str) -> DecisionOutput:
    return DecisionOutput(decision=outcome, rationale=rationale, forced=False)  # type: ignore[arg-type]
