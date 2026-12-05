"""Constraint validation: floors, latency, size, interpretability, spread."""

from __future__ import annotations

import pytest

from neuralpilot.schemas import (
    AttemptResult,
    Constraint,
    MetricSummary,
    ResourceUsage,
    SplitSpec,
)
from neuralpilot.validation import constraints


def _attempt(**overrides) -> AttemptResult:
    values = {
        "model_family": "LinearModel",
        "primary_metric": "f1_weighted",
        "cv": {
            "f1_weighted": MetricSummary(
                mean=0.82, std=0.01, folds=[0.81, 0.82, 0.83]
            )
        },
        "split": SplitSpec(strategy="stratified"),
        "resources": ResourceUsage(
            train_s=10.0,
            hpo_s=2.0,
            latency_ms_per_1k=25.0,
            model_bytes=5 * 1024 * 1024,
        ),
    }
    values.update(overrides)
    return AttemptResult(**values)


def _constraint(name: str, threshold, kind: str = "hard") -> Constraint:
    return Constraint(name=name, kind=kind, threshold=threshold)


def test_metric_floor_prefers_the_holdout_metric_then_the_cv_mean():
    with_holdout = constraints.check_constraint(
        _constraint("min_primary_metric", 0.8),
        _attempt(),
        model_family="LinearModel",
        metrics={"f1_weighted": 0.82},
    )
    with_cv = constraints.check_constraint(
        _constraint("min_primary_metric", 0.8), _attempt(), model_family="LinearModel"
    )

    assert with_holdout.passed and with_holdout.measured == pytest.approx(0.82)
    assert with_cv.passed and with_cv.measured == pytest.approx(0.82)
    assert with_holdout.explanation == "primary metric 0.82 >= 0.8"


def test_failure_records_the_measured_value_and_threshold():
    result = constraints.check_constraint(
        _constraint("min_primary_metric", 0.9),
        _attempt(),
        model_family="LinearModel",
        metrics={"f1_weighted": 0.82},
    )

    assert not result.passed
    assert result.measured == pytest.approx(0.82)
    assert result.threshold == 0.9


def test_soft_constraint_is_reported_but_does_not_change_feasibility():
    results = constraints.check_constraints(
        [_constraint("max_latency_ms_per_1k", 10.0, kind="soft")],
        _attempt(),
        model_family="LinearModel",
    )

    assert len(results) == 1 and not results[0].passed
    assert results[0].kind == "soft"
    assert constraints.feasible(results)
    assert constraints.violations(results) == results


def test_hard_latency_limit_decides_feasibility():
    limit = _constraint("max_latency_ms_per_1k", 25.0)

    at_limit = constraints.check_constraint(limit, _attempt(), model_family="LinearModel")
    above = constraints.check_constraint(
        limit,
        _attempt(
            resources=ResourceUsage(
                train_s=1.0, hpo_s=1.0, latency_ms_per_1k=25.1
            )
        ),
        model_family="LinearModel",
    )

    assert at_limit.passed and not above.passed
    assert not constraints.feasible([above])


def test_glass_box_requires_a_glass_box_family():
    constraint = _constraint("interpretability", "glass_box")

    tree = constraints.check_constraint(
        constraint, _attempt(model_family="DecisionTree"), model_family="DecisionTree"
    )
    xgboost = constraints.check_constraint(
        constraint, _attempt(model_family="XGBoost"), model_family="XGBoost"
    )

    assert tree.passed and not xgboost.passed
    assert "not glass-box" in xgboost.explanation


def test_explainable_accepts_every_class_except_deep(monkeypatch):
    constraint = _constraint("interpretability", "explainable")

    assert constraints.check_constraint(
        constraint, _attempt(model_family="XGBoost"), model_family="XGBoost"
    ).passed

    monkeypatch.setattr(
        constraints.scoring, "interpretability_class", lambda family: "deep"
    )
    deep = constraints.check_constraint(
        constraint, _attempt(model_family="XGBoost"), model_family="XGBoost"
    )
    assert not deep.passed and "not explainable" in deep.explanation


def test_unmeasured_limit_fails_instead_of_passing():
    result = constraints.check_constraint(
        _constraint("max_model_mb", 10.0),
        _attempt(
            resources=ResourceUsage(train_s=1.0, hpo_s=1.0, latency_ms_per_1k=2.0)
        ),
        model_family="LinearModel",
    )

    assert not result.passed
    assert result.measured is None
    assert "was not measured" in result.explanation


def test_model_size_cv_spread_and_training_time_limits():
    sizes = constraints.check_constraints(
        [
            _constraint("max_model_mb", 5.0),
            _constraint("max_cv_std", 0.02),
            _constraint("max_train_seconds", 12.0),
        ],
        _attempt(),
        model_family="LinearModel",
    )
    too_tight = constraints.check_constraints(
        [
            _constraint("max_model_mb", 4.9),
            _constraint("max_cv_std", 0.005),
            _constraint("max_train_seconds", 11.0),
        ],
        _attempt(),
        model_family="LinearModel",
    )

    assert all(result.passed for result in sizes)
    assert sizes[0].measured == pytest.approx(5.0)
    assert [result.passed for result in too_tight] == [False, False, False]
    assert too_tight[2].measured == pytest.approx(12.0)


def test_closest_per_violation_keeps_the_smallest_numeric_gap():
    limit = [_constraint("max_latency_ms_per_1k", 100.0)]

    def latency(value: float):
        return _attempt(
            resources=ResourceUsage(
                train_s=1.0, hpo_s=1.0, latency_ms_per_1k=value
            )
        )

    entries = [
        ("run-far", constraints.check_constraints(limit, latency(130.0), model_family="X")),
        ("run-near", constraints.check_constraints(limit, latency(120.0), model_family="X")),
    ]
    closest = constraints.closest_per_violation(entries)

    assert closest["max_latency_ms_per_1k"]["attempt"] == "run-near"
    assert closest["max_latency_ms_per_1k"]["gap"] == pytest.approx(20.0)


def test_string_and_unmeasured_violations_keep_the_first_attempt():
    glass = _constraint("interpretability", "glass_box")
    results = constraints.check_constraints(
        [glass], _attempt(model_family="XGBoost"), model_family="XGBoost"
    )
    missing = constraints.check_constraints(
        [_constraint("max_model_mb", 10.0)],
        _attempt(
            resources=ResourceUsage(train_s=1.0, hpo_s=1.0, latency_ms_per_1k=2.0)
        ),
        model_family="LinearModel",
    )

    closest = constraints.closest_per_violation(
        [("first", results), ("second", missing)]
    )
    assert closest["interpretability"]["attempt"] == "first"
    assert closest["interpretability"]["gap"] is None
    assert closest["max_model_mb"]["attempt"] == "second"
