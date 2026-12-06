"""The orchestrator's deterministic guardrails over the Decision Agent."""

from __future__ import annotations

from types import SimpleNamespace

from neuralpilot.graph.decision import guard_decision, proposal_present, should_continue
from neuralpilot.schemas import DecisionOutput, ReflectionOutput


def best_attempt(feasible: bool = True):
    return SimpleNamespace(iteration=1, validation=SimpleNamespace(feasible=feasible))


def proposal() -> ReflectionOutput:
    return ReflectionOutput(
        weakest_block="model_family",
        rationale="a tree generalises better",
        proposed_action="change_model",
        suggestions=[
            {"category": "model_family", "component": "DecisionTree", "rationale": "trees"}
        ],
    )


def without_proposal() -> ReflectionOutput:
    return ReflectionOutput(
        weakest_block="hyperparameters",
        rationale="nothing to change",
        proposed_action="none",
        suggestions=[],
    )


def test_accepting_without_an_attempt_is_forced_to_stop():
    guarded = guard_decision(
        DecisionOutput(decision="accept", rationale="looks good"),
        state={"iteration": 2, "max_iterations": 5, "best": None},
    )

    assert guarded.decision == "stop" and guarded.forced
    assert "no completed attempt" in guarded.rationale


def test_accepting_an_infeasible_attempt_replans():
    guarded = guard_decision(
        DecisionOutput(decision="accept", rationale="looks good"),
        state={"iteration": 2, "max_iterations": 5, "best": best_attempt(False)},
    )

    assert guarded.decision == "replan" and not guarded.forced
    assert "hard constraint" in guarded.rationale


def test_refining_without_a_checked_proposal_replans():
    guarded = guard_decision(
        DecisionOutput(decision="refine", rationale="again"),
        state={
            "iteration": 2,
            "max_iterations": 5,
            "best": best_attempt(),
            "reflection": without_proposal(),
            "plan": object(),
        },
    )

    assert guarded.decision == "replan"
    assert "no checked reflection" in guarded.rationale


def test_refining_without_an_executed_plan_replans():
    guarded = guard_decision(
        DecisionOutput(decision="refine", rationale="again"),
        state={
            "iteration": 2,
            "max_iterations": 5,
            "best": best_attempt(),
            "reflection": proposal(),
            "plan": None,
        },
    )

    assert guarded.decision == "replan"
    assert "no executed plan" in guarded.rationale


def test_a_cancellation_forces_stop_before_anything_else():
    guarded = guard_decision(
        DecisionOutput(decision="refine", rationale="again"),
        state={
            "iteration": 2,
            "max_iterations": 5,
            "best": best_attempt(),
            "reflection": proposal(),
            "cancelled": True,
        },
    )

    assert guarded.decision == "stop" and guarded.forced
    assert "cancelled" in guarded.rationale


def test_the_iteration_cap_forces_stop():
    guarded = guard_decision(
        DecisionOutput(decision="refine", rationale="again"),
        state={
            "iteration": 5,
            "max_iterations": 5,
            "best": best_attempt(),
            "reflection": proposal(),
        },
    )

    assert guarded.decision == "stop" and guarded.forced
    assert "cap of 5" in guarded.rationale


def test_a_valid_decision_passes_through_unchanged():
    decision = DecisionOutput(decision="refine", rationale="again")
    guarded = guard_decision(
        decision,
        state={
            "iteration": 2,
            "max_iterations": 5,
            "best": best_attempt(),
            "reflection": proposal(),
            "plan": object(),
        },
    )

    assert guarded == decision
    assert should_continue(guarded) is True
    assert proposal_present(proposal()) is True
    assert proposal_present(without_proposal()) is False
