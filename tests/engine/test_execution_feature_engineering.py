"""Feature-engineering integration and its width guardrails."""

from __future__ import annotations

import numpy as np
import pytest

from neuralpilot.engine.feature_engineering import (
    build_feature_engineering,
    collect_feature_engineering_notes,
)
from neuralpilot.errors import InvalidPlanError
from neuralpilot.schemas import FeatureEngineeringStep


def _matrix(width: int = 4, rows: int = 40) -> np.ndarray:
    rng = np.random.default_rng(9)
    return rng.normal(size=(rows, width))


def test_no_steps_produces_no_pipeline():
    build = build_feature_engineering([], problem_type="regression")

    assert build.pipeline is None
    assert build.steps == []


def test_polynomial_features_adds_interaction_columns():
    build = build_feature_engineering(
        [FeatureEngineeringStep(name="PolynomialFeatures", params={"degree": 2})],
        problem_type="regression",
    )
    transformed = build.pipeline.fit_transform(_matrix(4))

    # Degree 2, no bias: 4 linear + 4 squared + 6 interactions.
    assert transformed.shape[1] == 14


def test_polynomial_features_is_skipped_on_very_wide_input():
    build = build_feature_engineering(
        [FeatureEngineeringStep(name="PolynomialFeatures", params={"degree": 2})],
        problem_type="regression",
    )
    matrix = _matrix(6)
    build.pipeline.named_steps["polynomialfeatures"].max_input_width = 3
    transformed = build.pipeline.fit_transform(matrix)

    assert transformed.shape[1] == 6
    notes = collect_feature_engineering_notes(build.pipeline)
    assert any("exceeds" in note for note in notes)


def test_select_k_best_clamps_k_to_the_available_width():
    build = build_feature_engineering(
        [FeatureEngineeringStep(name="SelectKBest", params={"k": 99})],
        problem_type="regression",
    )
    transformed = build.pipeline.fit_transform(_matrix(4), np.arange(40))

    assert transformed.shape[1] == 4
    notes = collect_feature_engineering_notes(build.pipeline)
    assert any("clamped" in note for note in notes)


def test_select_k_best_uses_task_appropriate_score_by_default():
    build = build_feature_engineering(
        [FeatureEngineeringStep(name="SelectKBest", params={"k": 2})],
        problem_type="classification",
    )
    assert any("f_classif" in note for note in build.notes)
    assert build.pipeline.named_steps["selectkbest"].score_func.__name__ == "f_classif"


def test_pca_clamps_integer_components():
    build = build_feature_engineering(
        [FeatureEngineeringStep(name="PCA", params={"n_components": 20})],
        problem_type="regression",
    )
    transformed = build.pipeline.fit_transform(_matrix(4))

    assert transformed.shape[1] == 4
    notes = collect_feature_engineering_notes(build.pipeline)
    assert any("PCA" in note for note in notes)


def test_unknown_step_is_skipped_with_a_warning():
    build = build_feature_engineering(
        [FeatureEngineeringStep(name="MagicEmbedding")], problem_type="regression"
    )

    assert build.pipeline is None
    assert any("skipped feature engineering" in note for note in build.notes)


def test_invalid_parameters_reject_the_plan():
    with pytest.raises(InvalidPlanError, match="not executable"):
        build_feature_engineering(
            [FeatureEngineeringStep(name="PolynomialFeatures", params={"degree": 9})],
            problem_type="regression",
        )


def test_steps_are_recorded_for_diagnostics():
    build = build_feature_engineering(
        [
            FeatureEngineeringStep(name="SelectKBest", params={"k": 3}),
            FeatureEngineeringStep(name="PCA", params={"n_components": 0.9}),
        ],
        problem_type="regression",
    )

    assert [step["name"] for step in build.steps] == ["SelectKBest", "PCA"]
    assert [name for name, _ in build.pipeline.steps] == ["selectkbest", "pca"]
