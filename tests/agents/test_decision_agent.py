"""Decision Agent: the forced guardrails and the four documented outcomes."""

from __future__ import annotations

from neuralpilot import config
from neuralpilot.agents.decision_agent import decide
from neuralpilot.schemas import ReflectionOutput


def proposal(action: str = "change_model") -> ReflectionOutput:
    return ReflectionOutput(
        weakest_block="model_family",
        rationale="boosting should capture the interaction",
        proposed_action=action,
        suggestions=[
            {
                "category": "model_family",
                "component": "XGBoost",
                "rationale": "boosting captures the interaction",
            }
        ],
    )


def test_cancellation_forces_stop():
    result = decide(iteration=2, max_iterations=5, scores=[0.7, 0.8], cancelled=True)

    assert result.decision == "stop" and result.forced
    assert "cancelled" in result.rationale


def test_an_exhausted_budget_forces_stop():
    result = decide(
        iteration=2, max_iterations=5, scores=[0.7, 0.8], budget_exhausted=True
    )

    assert result.decision == "stop" and result.forced
    assert "budget" in result.rationale


def test_the_iteration_cap_forces_stop_before_acceptance():
    result = decide(
        iteration=5,
        max_iterations=5,
        scores=[0.5, 0.8],
        best_iteration=2,
    )

    assert result.decision == "stop" and result.forced
    assert "cap of 5" in result.rationale


def test_a_score_plateau_forces_stop():
    scores = [0.80, 0.805, 0.807]

    result = decide(
        iteration=3,
        max_iterations=5,
        scores=scores,
        weakest_blocks=["model_family"] * 3,
        best_iteration=1,
    )

    assert result.decision == "stop" and result.forced
    assert "plateaued" in result.rationale


def test_a_repeated_weakest_block_forces_stop():
    result = decide(
        iteration=3,
        max_iterations=5,
        scores=[0.8, 0.8, 0.8],
        weakest_blocks=["hyperparameters", "hyperparameters", "hyperparameters"],
        best_iteration=1,
    )

    assert result.decision == "stop" and result.forced


def test_a_feasible_improving_run_is_accepted():
    result = decide(
        iteration=2,
        max_iterations=5,
        scores=[0.5, 0.8],
        weakest_blocks=["preprocessing", "model_family"],
        best_iteration=2,
    )

    assert result.decision == "accept" and not result.forced
    assert "iteration 2" in result.rationale


def test_an_infeasible_best_attempt_is_never_accepted():
    result = decide(
        iteration=2,
        max_iterations=5,
        scores=[0.5, 0.8],
        best_iteration=2,
        best_feasible=False,
    )

    assert result.decision == "replan"
    assert "cannot be accepted" in result.rationale


def test_a_reflection_proposal_refines():
    result = decide(
        iteration=2,
        max_iterations=5,
        scores=[0.5, 0.8],
        weakest_blocks=["preprocessing", "model_family"],
        best_iteration=2,
        reflection=proposal(),
    )

    assert result.decision == "refine"
    assert result.rationale == "boosting should capture the interaction"


def test_the_first_iteration_is_never_accepted():
    result = decide(
        iteration=1,
        max_iterations=5,
        scores=[0.8],
        best_iteration=1,
    )

    assert result.decision == "replan"


def test_a_guarded_reflection_without_suggestions_cannot_refine():
    empty = ReflectionOutput(
        weakest_block="hyperparameters",
        rationale="nothing actionable",
        proposed_action="none",
        suggestions=[],
    )

    result = decide(
        iteration=2,
        max_iterations=5,
        scores=[0.5, 0.8],
        best_iteration=2,
        reflection=empty,
    )

    assert result.decision == "accept"


def test_the_plateau_threshold_is_the_configured_one():
    above = [0.5, 0.5, 0.5 + config.PLATEAU_SCORE_DELTA_PCT / 50.0]
    below = [0.5, 0.5, 0.5 + config.PLATEAU_SCORE_DELTA_PCT / 400.0]

    accepted = decide(iteration=2, max_iterations=5, scores=above, best_iteration=2)
    stopped = decide(iteration=2, max_iterations=5, scores=below, best_iteration=2)

    assert accepted.decision == "accept"
    assert stopped.decision == "stop" and stopped.forced
