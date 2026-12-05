"""Training: fitting, GPU->CPU fallback and visible errors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression

from neuralpilot.engine import training
from neuralpilot.errors import TrainingError


class ExplodingEstimator(BaseEstimator):
    def fit(self, X, y=None):  # noqa: N803 - sklearn convention
        raise RuntimeError("kaboom")

    def predict(self, X):  # noqa: N803
        return np.zeros(len(X))


def _data(rows: int = 40):
    rng = np.random.default_rng(2)
    features = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows)})
    target = pd.Series(2.0 * features["a"] + rng.normal(0, 0.1, rows))
    return features, target


def test_fit_pipeline_returns_a_fitted_model():
    features, target = _data()
    outcome = training.fit_pipeline(LinearRegression(), features, target)

    assert hasattr(outcome.pipeline, "coef_")
    assert outcome.duration_s >= 0
    assert outcome.gpu_fallback is False


def test_fit_failure_is_raised_with_details():
    features, target = _data()
    with pytest.raises(TrainingError) as info:
        training.fit_pipeline(
            ExplodingEstimator(),
            features,
            target,
            context={"model_family": "RandomForest"},
        )

    assert "kaboom" in info.value.message
    assert info.value.details["error_type"] == "RuntimeError"
    assert info.value.details["model_family"] == "RandomForest"


def test_failed_gpu_fit_is_retrained_on_cpu():
    features, target = _data()
    outcome = training.fit_pipeline(
        ExplodingEstimator(),
        features,
        target,
        device={"gpu_requested": True, "xgboost_device": "cuda", "catboost_task_type": "GPU"},
        cpu_rebuilder=LinearRegression,
    )

    assert outcome.gpu_fallback is True
    assert hasattr(outcome.pipeline, "coef_")
    assert outcome.device["fallback"] is True
    assert outcome.device["xgboost_device"] == "cpu"
    assert "retrained on CPU" in outcome.notes[0]


def test_gpu_and_cpu_failures_are_both_reported():
    features, target = _data()
    with pytest.raises(TrainingError) as info:
        training.fit_pipeline(
            ExplodingEstimator(),
            features,
            target,
            device={"gpu_requested": True},
            cpu_rebuilder=ExplodingEstimator,
        )

    assert "gpu_error" in info.value.details
    assert "cpu_error" in info.value.details


def test_cpu_failure_does_not_retry():
    features, target = _data()
    with pytest.raises(TrainingError):
        training.fit_pipeline(
            ExplodingEstimator(),
            features,
            target,
            device={"gpu_requested": False},
            cpu_rebuilder=LinearRegression,
        )


def test_baseline_and_tuned_training_helpers():
    features, target = _data()
    baseline = training.train_baseline(LinearRegression, features, target)
    tuned = training.train_tuned(
        lambda params: LinearRegression(**params),
        {"fit_intercept": False},
        features,
        target,
    )

    assert hasattr(baseline.pipeline, "coef_")
    assert hasattr(tuned.pipeline, "coef_")
    assert tuned.pipeline.fit_intercept is False


def test_peak_memory_is_none_or_a_float():
    value = training.measure_peak_rss_mb()

    assert value is None or (isinstance(value, float) and value > 0)
