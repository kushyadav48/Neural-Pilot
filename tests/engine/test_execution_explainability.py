"""Explainability: SHAP on request, bounded samples and graceful fallbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from neuralpilot.engine import explainability, preprocessing


def _frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(12)
    signal = rng.normal(size=rows)
    return pd.DataFrame(
        {
            "signal": signal,
            "noise": rng.normal(size=rows),
            "seed": rng.normal(size=rows),
            "target": (signal + 0.3 * rng.normal(size=rows) > 0).astype(int),
        }
    )


def _fitted_forest(frame: pd.DataFrame) -> Pipeline:
    features = frame.drop(columns="target")
    pipeline = Pipeline(
        [
            ("preprocess", preprocessing.build_preprocessor(features, [])),
            ("model", RandomForestClassifier(n_estimators=20, random_state=0)),
        ]
    )
    pipeline.fit(features, frame["target"])
    return pipeline


def test_tree_model_explanation_ranks_the_informative_feature_first():
    frame = _frame()
    pipeline = _fitted_forest(frame)

    explanation = explainability.explain_pipeline(
        pipeline, frame.drop(columns="target"), problem_type="classification", max_rows=60
    )

    assert explanation.available is True
    assert explanation.method == "shap"
    assert explanation.n_samples == 60
    assert explanation.top_features
    assert explanation.top_features[0]["feature"] == "signal"
    values = [entry["mean_abs_shap"] for entry in explanation.top_features]
    assert values == sorted(values, reverse=True)


def test_explanation_summary_is_json_safe():
    frame = _frame()
    pipeline = _fitted_forest(frame)
    explanation = explainability.explain_pipeline(
        pipeline, frame.drop(columns="target"), problem_type="classification", max_rows=40
    )

    summary = explanation.to_summary()
    assert summary is not None
    assert summary["method"] == "shap"
    assert isinstance(summary["top_features"][0]["mean_abs_shap"], float)


def test_zero_row_budget_returns_no_explanation():
    frame = _frame()
    pipeline = _fitted_forest(frame)

    explanation = explainability.explain_pipeline(
        pipeline, frame.drop(columns="target"), problem_type="classification", max_rows=0
    )

    assert explanation.available is False
    assert explanation.to_summary() is None


def test_linear_model_gets_a_shap_or_native_explanation():
    frame = _frame()
    features = frame.drop(columns="target")
    pipeline = Pipeline(
        [
            ("preprocess", preprocessing.build_preprocessor(features, [])),
            ("model", LogisticRegression()),
        ]
    )
    pipeline.fit(features, frame["target"])

    explanation = explainability.explain_pipeline(
        pipeline, features, problem_type="classification", max_rows=50
    )

    assert explanation.top_features
    assert explanation.method in {"shap", "native_importance"}


def test_unsupported_estimator_reports_the_reason():
    frame = _frame()
    features = frame.drop(columns="target")

    class Opaque:
        def predict(self, values):
            return np.zeros(len(values))

    pipeline = Pipeline(
        [("preprocess", preprocessing.build_preprocessor(features, [])), ("model", Opaque())]
    )
    explanation = explainability.explain_pipeline(
        pipeline, features, problem_type="classification", max_rows=20
    )

    assert explanation.available is False
    assert explanation.error is not None
