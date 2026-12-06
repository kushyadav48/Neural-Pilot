"""Requirement Understanding Agent: target, task type, weights, clarification."""

from __future__ import annotations

import pytest

from neuralpilot import config
from neuralpilot.agents.requirement_agent import needs_clarification, understand_requirement


def meta(**overrides) -> dict:
    data = {
        "n_rows": 1000,
        "n_cols": 3,
        "n_classes": 2,
        "missing_pct": 0.1,
        "categorical_ratio": 0.67,
        "columns": [
            {
                "name": "tenure",
                "dtype": "int64",
                "n_unique": 72,
                "missing_pct": 0.0,
                "is_categorical": False,
            },
            {
                "name": "contract",
                "dtype": "object",
                "n_unique": 3,
                "missing_pct": 0.0,
                "is_categorical": True,
            },
            {
                "name": "churn",
                "dtype": "object",
                "n_unique": 2,
                "missing_pct": 0.0,
                "is_categorical": True,
            },
        ],
    }
    data.update(overrides)
    return data


def reply(**overrides) -> dict:
    data = {
        "target_column": "churn",
        "target_confidence": 0.95,
        "problem_type": "classification",
        "constraint_weights": {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        "weight_confidence": 0.9,
        "assumptions": [],
    }
    data.update(overrides)
    return data


def test_a_confident_understanding_needs_no_clarification(fake_caller):
    caller = fake_caller(reply())

    result = understand_requirement("predict churn", meta(), llm=caller)

    assert result.spec.target_column == "churn"
    assert result.spec.problem_type == "classification"
    assert result.clarifying_question is None
    assert needs_clarification(result) is False
    assert "churn" in caller.prompts[0] and "tenure" in caller.prompts[0]


def test_a_low_target_confidence_asks_exactly_one_question(fake_caller):
    caller = fake_caller(reply(target_confidence=0.4))

    result = understand_requirement("predict something", meta(), llm=caller)

    assert needs_clarification(result) is True
    question = result.clarifying_question
    assert question is not None and question.count("?") == 1
    assert "'churn'" in question and "'contract'" in question
    assert result.spec.target_confidence == pytest.approx(0.4)


def test_an_unknown_target_column_is_zero_confidence_and_named_in_the_question(
    fake_caller,
):
    caller = fake_caller(reply(target_column="churn_total", target_confidence=0.9))

    result = understand_requirement("predict churn_total", meta(), llm=caller)

    assert result.spec.target_confidence == 0.0
    assert result.clarifying_question is not None
    assert "'churn_total' is not a column" in result.clarifying_question
    assert any("not a column" in note for note in result.notes)


def test_low_weight_confidence_uses_defaults_without_asking(fake_caller):
    caller = fake_caller(
        reply(
            constraint_weights={"accuracy": 0.9, "latency": 0.05, "interpretability": 0.05},
            weight_confidence=0.3,
        )
    )

    result = understand_requirement("predict churn", meta(), llm=caller)

    assert result.spec.constraint_weights.model_dump() == config.DEFAULT_CONSTRAINT_WEIGHTS
    assert result.clarifying_question is None
    assert any("default weights" in note for note in result.notes)


def test_weights_are_always_normalized(fake_caller):
    caller = fake_caller(
        reply(
            constraint_weights={"accuracy": 2.0, "latency": 1.0, "interpretability": 1.0}
        )
    )

    result = understand_requirement("predict churn", meta(), llm=caller)

    weights = result.spec.constraint_weights
    assert (weights.accuracy, weights.latency, weights.interpretability) == pytest.approx(
        (0.5, 0.25, 0.25)
    )


def test_a_primary_metric_that_does_not_fit_the_task_is_dropped(fake_caller):
    caller = fake_caller(reply(primary_metric="rmse"))

    result = understand_requirement("predict churn", meta(), llm=caller)

    assert result.spec.primary_metric is None
    assert any("does not fit classification" in note for note in result.notes)


def test_a_time_column_that_does_not_exist_is_dropped(fake_caller):
    caller = fake_caller(reply(time_column="signup_date"))

    result = understand_requirement("predict churn", meta(), llm=caller)

    assert result.spec.time_column is None
    assert any("signup_date" in note for note in result.notes)


def test_a_regression_reply_for_a_categorical_target_is_classification(fake_caller):
    caller = fake_caller(reply(problem_type="regression"))

    result = understand_requirement("predict churn", meta(), llm=caller)

    assert result.spec.problem_type == "classification"
    assert any("categorical, so classification" in note for note in result.notes)


def test_a_classification_reply_with_too_many_classes_is_regression(fake_caller):
    columns = meta()["columns"]
    columns.append(
        {
            "name": "revenue",
            "dtype": "float64",
            "n_unique": config.TARGET_MAX_CLASSES + 10,
            "missing_pct": 0.0,
            "is_categorical": False,
        }
    )
    caller = fake_caller(reply(target_column="revenue"))

    result = understand_requirement("predict revenue", meta(columns=columns), llm=caller)

    assert result.spec.problem_type == "regression"
    assert any("regression is used" in note for note in result.notes)
