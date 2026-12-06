"""Plan signatures, the deterministic fallback plan and clarification handling."""

from __future__ import annotations

import pandas as pd

from neuralpilot import config
from neuralpilot.graph import nodes
from neuralpilot.graph.plans import (
    deterministic_plan,
    plan_signature,
    plan_summary,
    restore_except,
)
from neuralpilot.schemas import PlanSpec, RequirementSpec
from neuralpilot.verification import verify_plan


def plan(**overrides) -> PlanSpec:
    data = {
        "preprocessing": [
            {"category": "encoder", "component": "OrdinalEncoder", "params": {}},
            {"category": "scaler", "component": "StandardScaler", "params": {}},
        ],
        "feature_engineering": [],
        "model_family": "LinearModel",
        "tuning": {"component": "NoTuning", "n_trials": 0},
        "rationale": "a linear baseline",
    }
    data.update(overrides)
    return PlanSpec.model_validate(data)


def requirement(**overrides) -> RequirementSpec:
    data = {
        "target_column": "churn",
        "target_confidence": 0.2,
        "problem_type": "classification",
        "constraint_weights": {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        "weight_confidence": 0.8,
        "primary_metric": "accuracy",
    }
    data.update(overrides)
    return RequirementSpec.model_validate(data)


META = {
    "n_rows": 120,
    "n_cols": 4,
    "columns": [
        {"name": "age", "n_unique": 40, "is_categorical": False},
        {"name": "income", "n_unique": 90, "is_categorical": False},
        {"name": "city", "n_unique": 3, "is_categorical": True},
        {"name": "churn", "n_unique": 2, "is_categorical": True},
    ],
}


def state(**overrides) -> dict:
    data = {
        "requirement": requirement(),
        "meta_features": META,
        "clarification_question": "Which column should be predicted?",
        "clarification_rounds": 0,
    }
    data.update(overrides)
    return data


# --- Signatures -----------------------------------------------------------------------


def test_the_signature_ignores_wording_and_evidence():
    first = plan(rationale="because the data is small", evidence_ids=["doc-1"])
    second = plan(rationale="a different sentence entirely", iteration=4)

    assert plan_signature(first) == plan_signature(second)
    assert plan_summary(first)["signature"] == plan_signature(first)


def test_the_signature_changes_with_the_configuration():
    base = plan_signature(plan())

    assert plan_signature(plan(model_family="DecisionTree")) != base
    assert plan_signature(plan(tuning={"component": "OptunaTPE", "n_trials": 5})) != base
    assert (
        plan_signature(
            plan(preprocessing=[{"category": "scaler", "component": "RobustScaler"}])
        )
        != base
    )


# --- The deterministic fallback --------------------------------------------------------


def test_the_deterministic_plan_is_a_registered_baseline():
    frame = pd.DataFrame(
        {
            "age": range(60),
            "city": [["a", "b", "c"][index % 3] for index in range(60)],
            "churn": [index % 2 for index in range(60)],
        }
    )
    fallback = deterministic_plan(requirement(), n_unique=3)

    verification = verify_plan(
        fallback, frame, problem_type="classification", target_column="churn"
    )

    assert verification.passed is True
    assert fallback.model_family == "RandomForest"
    assert fallback.tuning.n_trials <= config.HPO_MAX_TRIALS
    assert [step.component for step in fallback.preprocessing] == [
        "OrdinalEncoder",
        "StandardScaler",
    ]


def test_a_refinement_cannot_change_a_block_it_was_not_diagnosed_for():
    previous = plan(model_family="LinearModel")
    proposed = plan(
        model_family="DecisionTree",
        preprocessing=[{"category": "scaler", "component": "RobustScaler"}],
    )

    restored, note = restore_except(proposed, previous, "model_family")

    assert restored.model_family == "DecisionTree"
    assert restored.preprocessing == previous.preprocessing
    assert "only the 'model_family' block" in note


# --- Clarification ----------------------------------------------------------------------


def test_a_named_column_resolves_the_requirement():
    result = nodes.apply_clarification(state(), "churn")

    assert result["status"] == "running"
    assert result["clarification_resolved"] is True
    assert result["clarification_rounds"] == 1
    assert result["clarification_question"] is None
    assert result["requirement"].target_column == "churn"
    assert result["requirement"].target_confidence == 1.0
    assert result["agent_decisions"][0]["outcome"] == "clarified"


def test_column_matching_is_case_insensitive_and_accepts_quotes():
    assert nodes.apply_clarification(state(), "  'CHURN' ")["requirement"].target_column == (
        "churn"
    )
    assert (
        nodes.apply_clarification(state(), "please predict churn for me")[
            "requirement"
        ].target_column
        == "churn"
    )


def test_an_unmatched_answer_asks_again():
    result = nodes.apply_clarification(state(), "the label column")

    assert result["status"] == "awaiting_clarification"
    assert result["clarification_resolved"] is False
    assert result["clarification_rounds"] == 1
    assert "Which column should be predicted" in result["clarification_question"]
    assert "churn" in result["clarification_question"]


def test_the_last_permitted_answer_fails_the_run():
    result = nodes.apply_clarification(
        state(clarification_rounds=config.MAX_CLARIFICATION_ROUNDS - 1), "nope"
    )

    assert result["status"] == "failed"
    assert result["failed_node"] == "clarify"
    assert "does not name a column" in result["error"]
    assert result["clarification_rounds"] == config.MAX_CLARIFICATION_ROUNDS


def test_a_confirmed_numeric_target_keeps_the_stated_task():
    updated = nodes.apply_clarification(state(), "age")["requirement"]

    assert updated.target_column == "age"
    assert updated.problem_type == "classification"  # the goal said classification
    assert updated.primary_metric == "accuracy"
