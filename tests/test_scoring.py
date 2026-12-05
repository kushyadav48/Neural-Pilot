"""Scoring: composite formula, normalization and the interpretability lookup."""

from __future__ import annotations

import pytest

from neuralpilot import config, scoring
from neuralpilot.errors import UnsupportedComponentError
from neuralpilot.schemas import ConstraintWeights


def test_composite_score_uses_the_default_weights():
    breakdown = scoring.composite_score(
        primary_metric="f1_weighted",
        primary_value=0.8,
        latency_ms_per_1k=50.0,
        model_family="LinearModel",
    )

    reference = config.LATENCY_REFERENCE_MS_PER_1K
    assert breakdown.accuracy_norm == pytest.approx(0.8)
    assert breakdown.latency_norm == pytest.approx(50.0 / reference)
    assert breakdown.interp_norm == pytest.approx(1.0)
    assert breakdown.composite_score == pytest.approx(
        0.7 * 0.8 + 0.15 * (1.0 - 50.0 / reference) + 0.15 * 1.0
    )


def test_supplied_weights_are_normalized():
    breakdown = scoring.composite_score(
        primary_metric="accuracy",
        primary_value=0.9,
        latency_ms_per_1k=0.0,
        model_family="LinearModel",
        weights={"accuracy": 2.0, "latency": 1.0, "interpretability": 1.0},
    )

    assert breakdown.weights == ConstraintWeights(
        accuracy=0.5, latency=0.25, interpretability=0.25
    )
    assert breakdown.composite_score == pytest.approx(0.5 * 0.9 + 0.25 * 1.0 + 0.25 * 1.0)


def test_latency_above_the_reference_makes_the_latency_term_negative():
    reference = config.LATENCY_REFERENCE_MS_PER_1K
    breakdown = scoring.composite_score(
        primary_metric="accuracy",
        primary_value=1.0,
        latency_ms_per_1k=3.0 * reference,
        model_family="LinearModel",
    )

    assert breakdown.latency_norm == pytest.approx(3.0)
    assert breakdown.composite_score == pytest.approx(0.7 + 0.15 * (1.0 - 3.0) + 0.15)


def test_regression_metrics_are_normalized():
    assert scoring.accuracy_norm("r2", 1.0) == pytest.approx(1.0)
    assert scoring.accuracy_norm("r2", -0.5) == 0.0
    assert scoring.accuracy_norm("rmse", 1.0) == pytest.approx(0.5)
    assert scoring.accuracy_norm("mae", 0.0) == pytest.approx(1.0)


def test_accuracy_is_clipped_to_zero_and_one():
    assert scoring.accuracy_norm("accuracy", 1.4) == 1.0
    assert scoring.accuracy_norm("f1_macro", -0.2) == 0.0


def test_unknown_primary_metric_is_rejected():
    with pytest.raises(ValueError, match="unknown primary metric"):
        scoring.accuracy_norm("lift", 0.9)


def test_latency_is_measured_against_the_fixed_reference():
    reference = config.LATENCY_REFERENCE_MS_PER_1K

    assert scoring.latency_norm(reference / 2.0) == pytest.approx(0.5)
    assert scoring.latency_norm(2.0 * reference) == pytest.approx(2.0)


def test_interpretability_comes_from_the_registry_classes():
    assert scoring.interpretability_class("LinearModel") == "linear"
    assert scoring.interpretability_norm("LinearModel") == 1.0
    assert scoring.interpretability_norm("DecisionTree") == 1.0
    assert scoring.interpretability_norm("RandomForest") == pytest.approx(0.6)
    assert scoring.interpretability_norm("GradientBoosting") == pytest.approx(0.6)
    assert scoring.interpretability_norm("XGBoost") == pytest.approx(0.4)
    assert scoring.interpretability_norm("CatBoost") == pytest.approx(0.4)

    with pytest.raises(UnsupportedComponentError):
        scoring.interpretability_norm("MysteryNet")


def test_the_same_attempt_scores_the_same_way():
    first = scoring.composite_score(
        primary_metric="f1_weighted",
        primary_value=0.77,
        latency_ms_per_1k=13.0,
        model_family="RandomForest",
    )
    second = scoring.composite_score(
        primary_metric="f1_weighted",
        primary_value=0.77,
        latency_ms_per_1k=13.0,
        model_family="RandomForest",
    )

    assert first == second
    assert first.to_dict()["composite_score"] == first.composite_score
