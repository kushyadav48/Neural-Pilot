"""Evaluation: metric values, primary-metric choice, CV summaries, latency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from neuralpilot.engine import evaluation, splits
from neuralpilot.schemas import SplitSpec


def test_classification_metrics_on_a_known_confusion_matrix():
    metrics = evaluation.compute_metrics(
        [0, 0, 1, 1], [0, 0, 1, 0], problem_type="classification"
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert 0.0 < metrics["f1_weighted"] < 1.0
    assert 0.0 < metrics["f1_macro"] < 1.0


def test_roc_auc_is_reported_when_scores_exist():
    metrics = evaluation.compute_metrics(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        problem_type="classification",
        y_score=np.array([0.1, 0.2, 0.8, 0.9]),
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_regression_metrics_on_perfect_and_offset_predictions():
    perfect = evaluation.compute_metrics(
        [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], problem_type="regression"
    )
    offset = evaluation.compute_metrics(
        [1.0, 2.0, 3.0], [2.0, 3.0, 4.0], problem_type="regression"
    )

    assert perfect["r2"] == pytest.approx(1.0)
    assert perfect["rmse"] == pytest.approx(0.0)
    assert offset["rmse"] == pytest.approx(1.0)
    assert offset["mae"] == pytest.approx(1.0)


def test_primary_metric_prefers_macro_f1_when_imbalanced():
    assert (
        evaluation.resolve_primary_metric(
            "classification", class_distribution={"common": 95, "rare": 5}
        )
        == "f1_macro"
    )
    assert (
        evaluation.resolve_primary_metric(
            "classification", class_distribution={"a": 50, "b": 50}
        )
        == "f1_weighted"
    )
    assert evaluation.resolve_primary_metric("regression") == "r2"


def test_metric_directions():
    assert evaluation.metric_direction("rmse") == "minimize"
    assert evaluation.metric_direction("mae") == "minimize"
    assert evaluation.metric_direction("r2") == "maximize"
    assert evaluation.metric_direction("f1_macro") == "maximize"


def test_cross_validation_summarises_every_metric():
    rng = np.random.default_rng(6)
    features = pd.DataFrame({"a": rng.normal(size=90), "b": rng.normal(size=90)})
    target = pd.Series(3.0 * features["a"] - features["b"] + rng.normal(0, 0.1, 90))
    split = splits.split_dataset(
        target,
        SplitSpec(strategy="random", test_size=0.2, n_folds=3, seed=4),
        problem_type="regression",
    )
    train_features = features.iloc[split.train_index].reset_index(drop=True)
    train_target = target.iloc[split.train_index].reset_index(drop=True)

    summaries = evaluation.cross_validate_pipeline(
        lambda: Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
        train_features,
        train_target,
        split.cv_folds,
        problem_type="regression",
    )

    assert set(summaries) == {"r2", "rmse", "mae"}
    assert len(summaries["r2"].folds) == len(split.cv_folds)
    assert summaries["r2"].mean > 0.8
    assert summaries["rmse"].mean >= 0.0
    assert len(summaries["rmse"].folds) == len(split.cv_folds)


def test_fitted_evaluation_uses_probabilities():
    rng = np.random.default_rng(7)
    features = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    target = pd.Series((features["a"] + features["b"] > 0).astype(int))
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    pipeline.fit(features, target)

    metrics = evaluation.evaluate_fitted(
        pipeline, features, target, problem_type="classification"
    )
    assert "roc_auc" in metrics
    assert metrics["accuracy"] > 0.8


def test_latency_is_reported_per_thousand_rows():
    rng = np.random.default_rng(8)
    features = pd.DataFrame({"a": rng.normal(size=50)})
    pipeline = LinearRegression().fit(features, np.arange(50))

    latency = evaluation.latency_ms_per_1k(pipeline, features, repeats=2)

    assert latency > 0.0
