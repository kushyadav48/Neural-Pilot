"""Deterministic plan verification: target checks, components and warnings."""

import numpy as np
import pandas as pd
import pytest

from neuralpilot.schemas import (
    FeatureEngineeringStep,
    PlanSpec,
    PreprocessingStep,
    TuningStrategy,
)
from neuralpilot.verification import verify_plan


def make_plan(
    *,
    encoder: str = "OneHotEncoder",
    scaler: str = "StandardScaler",
    model_family: str = "RandomForest",
    tuner: str = "OptunaRandom",
    encoder_params: dict | None = None,
    feature_engineering: list[FeatureEngineeringStep] | None = None,
) -> PlanSpec:
    return PlanSpec(
        preprocessing=[
            PreprocessingStep(
                category="encoder", component=encoder, params=encoder_params or {}
            ),
            PreprocessingStep(category="scaler", component=scaler),
        ],
        feature_engineering=list(feature_engineering or []),
        model_family=model_family,
        tuning=TuningStrategy(component=tuner),
    )


@pytest.fixture
def classification_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame(
        {
            "age": rng.integers(18, 70, n).astype(float),
            "spend": np.round(rng.uniform(5, 200, n), 2),
            "plan": rng.choice(["basic", "plus", "pro"], n),
            "churn": rng.choice(["no", "yes"], n),
        }
    )


@pytest.fixture
def regression_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 120
    area = rng.uniform(30, 200, n)
    return pd.DataFrame(
        {
            "area": area,
            "rooms": rng.integers(1, 6, n).astype(float),
            "price": 1_000 * area + 500 * rng.normal(size=n),
        }
    )


def verify(
    frame: pd.DataFrame,
    *,
    plan: PlanSpec | None = None,
    problem_type: str = "classification",
    target_column: str = "churn",
):
    return verify_plan(
        plan or make_plan(),
        frame,
        problem_type=problem_type,
        target_column=target_column,
    )


# --- Clean plans ---------------------------------------------------------------


def test_a_clean_plan_passes_without_fallbacks_or_warnings(classification_frame):
    result = verify(classification_frame)

    assert result.passed is True
    assert result.failures == []
    assert result.warnings == []
    assert result.fallbacks == []


def test_a_clean_regression_plan_passes(regression_frame):
    result = verify(
        regression_frame,
        plan=make_plan(encoder="OrdinalEncoder"),
        problem_type="regression",
        target_column="price",
    )
    assert result.passed is True
    assert result.failures == []


# --- Target checks -------------------------------------------------------------


def test_a_missing_target_column_fails(classification_frame):
    result = verify(classification_frame, target_column="absent")
    assert result.passed is False
    assert result.failures == ["target column 'absent' is not present in the dataset"]


def test_a_target_with_no_values_fails(classification_frame):
    frame = classification_frame.assign(churn=[None] * len(classification_frame))
    result = verify(frame)
    assert result.passed is False
    assert "has no values" in result.failures[0]


def test_a_classification_target_needs_at_least_two_classes(classification_frame):
    frame = classification_frame.assign(churn="no")
    result = verify(frame)
    assert result.passed is False
    assert result.failures == [
        "classification target 'churn' has 1 unique class(es); at least 2 are required"
    ]


def test_a_regression_target_must_be_numeric(regression_frame):
    frame = regression_frame.assign(price=["low", "high"] * (len(regression_frame) // 2))
    result = verify(frame, problem_type="regression", target_column="price")
    assert result.passed is False
    assert any(
        "regression target 'price' is not numeric" in failure for failure in result.failures
    )


def test_a_regression_target_with_one_value_fails(regression_frame):
    frame = regression_frame.assign(price=1.0)
    result = verify(frame, problem_type="regression", target_column="price")
    assert result.passed is False
    assert any("nothing to predict" in failure for failure in result.failures)


def test_target_missing_values_above_the_threshold_fail():
    frame = pd.DataFrame({"feature": range(10), "label": ["a", "b"] + [None] * 8})
    result = verify(frame, target_column="label")
    assert result.passed is False
    assert result.failures == [
        "target 'label' has 80.0% missing values, above the permitted 70%"
    ]


def test_target_missing_values_at_the_threshold_are_allowed():
    frame = pd.DataFrame({"feature": range(10), "label": ["a", "b", "a"] + [None] * 7})
    result = verify(frame, target_column="label")
    assert result.passed is True
    assert result.failures == []


# --- Components ----------------------------------------------------------------


def test_an_unregistered_component_falls_back_instead_of_failing(classification_frame):
    result = verify(classification_frame, plan=make_plan(encoder="TargetEncoder"))

    assert result.passed is True
    assert result.failures == []
    assert len(result.fallbacks) == 1
    assert result.fallbacks[0]["category"] == "encoder"
    assert result.fallbacks[0]["requested"] == "TargetEncoder"
    assert result.fallbacks[0]["selected"] == "OrdinalEncoder"
    assert result.fallbacks[0]["reason"]
    assert any("component fallback (encoder)" in warning for warning in result.warnings)


def test_an_unregistered_model_and_tuner_also_fall_back(classification_frame):
    result = verify(
        classification_frame, plan=make_plan(model_family="Ridge", tuner="Optuna")
    )
    selected = {record["category"]: record["selected"] for record in result.fallbacks}

    assert result.passed is True
    assert selected == {"model_family": "RandomForest", "tuner": "OptunaRandom"}


def test_invalid_pipeline_parameters_fail(classification_frame):
    plan = make_plan(
        encoder="OrdinalEncoder", encoder_params={"handle_unknown": "explode"}
    )
    result = verify(classification_frame, plan=plan)

    assert result.passed is False
    assert any(
        "invalid encoder parameters for 'OrdinalEncoder'" in failure
        and "handle_unknown" in failure
        for failure in result.failures
    )


def test_an_unknown_profile_parameter_is_rejected(classification_frame):
    plan = make_plan(encoder="OneHotEncoder", encoder_params={"squash": True})
    result = verify(classification_frame, plan=plan)
    assert result.passed is False
    assert any("not a OneHotEncoder parameter" in failure for failure in result.failures)


# --- Warnings ------------------------------------------------------------------


def test_class_imbalance_is_a_warning(classification_frame):
    n = 100
    frame = pd.DataFrame(
        {
            "feature": np.arange(n, dtype=float),
            "label": ["rare"] * 5 + ["common"] * 95,
        }
    )
    result = verify(frame, target_column="label")

    assert result.passed is True
    assert any("imbalanced" in warning for warning in result.warnings)


def test_an_excessive_feature_to_row_ratio_is_a_warning():
    frame = pd.DataFrame(
        {
            "a": np.arange(10, dtype=float),
            "b": np.arange(10, dtype=float) * 2,
            "c": np.arange(10, dtype=float) * 3,
            "label": [0, 1] * 5,
        }
    )
    result = verify(frame, target_column="label")

    assert result.passed is True
    assert any("feature-to-row ratio" in warning for warning in result.warnings)


def test_an_unknown_feature_engineering_step_is_skipped_with_a_diagnostic(
    classification_frame,
):
    plan = make_plan(feature_engineering=[FeatureEngineeringStep(name="SMOTE")])
    result = verify(classification_frame, plan=plan)

    assert result.passed is True
    assert result.failures == []
    assert result.warnings == [
        "skipped feature engineering 'SMOTE': 'SMOTE' is not a registered "
        "feature-engineering operation"
    ]


def test_invalid_feature_engineering_parameters_fail(classification_frame):
    plan = make_plan(
        feature_engineering=[FeatureEngineeringStep(name="PCA", params={"n_components": 0})]
    )
    result = verify(classification_frame, plan=plan)

    assert result.passed is False
    assert any(
        "invalid feature-engineering parameters for 'PCA'" in failure
        for failure in result.failures
    )


def test_an_encoder_without_categorical_features_warns():
    frame = pd.DataFrame(
        {
            "a": np.arange(30, dtype=float),
            "b": np.arange(30, dtype=float) * 2,
            "label": [0, 1] * 15,
        }
    )
    result = verify(frame, target_column="label")

    assert result.passed is True
    assert result.warnings == [
        "encoder 'OneHotEncoder' is configured but the dataset has no categorical "
        "feature to encode"
    ]


# --- Determinism ---------------------------------------------------------------


def test_verification_is_deterministic_and_does_not_modify_the_frame(
    classification_frame,
):
    frame = classification_frame.copy(deep=True)
    plan = make_plan(encoder="TargetEncoder", model_family="Ridge")

    first = verify(frame, plan=plan)
    second = verify(frame, plan=plan)

    assert first.model_dump() == second.model_dump()
    pd.testing.assert_frame_equal(classification_frame, frame)


def test_an_unsupported_problem_type_is_rejected(classification_frame):
    with pytest.raises(ValueError, match="problem type"):
        verify_plan(
            make_plan(),
            classification_frame,
            problem_type="clustering",
            target_column="churn",
        )


def test_verification_needs_a_dataframe(classification_frame):
    with pytest.raises(TypeError, match="DataFrame"):
        verify_plan(
            make_plan(),
            classification_frame.to_dict(),
            problem_type="classification",
            target_column="churn",
        )
