"""Preprocessing: imputation, scaling, encoding and train-only fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neuralpilot.engine import preprocessing
from neuralpilot.errors import InvalidPlanError
from neuralpilot.schemas import PreprocessingStep

ENCODER = PreprocessingStep(category="encoder", component="OneHotEncoder")
SCALER = PreprocessingStep(category="scaler", component="StandardScaler")


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    return pd.DataFrame(
        {
            "a": rng.normal(10, 3, 120),
            "b": rng.normal(-2, 1, 120),
            "cat": rng.choice(["x", "y", "z"], 120),
        }
    )


def test_preprocessor_imputes_scales_and_encodes():
    frame = _frame()
    frame.loc[:9, "a"] = np.nan
    frame.loc[:5, "cat"] = None
    transformer = preprocessing.build_preprocessor(frame, [ENCODER, SCALER])
    matrix = transformer.fit_transform(frame)
    values = np.asarray(matrix, dtype=float)

    assert not np.isnan(values).any()
    # 2 numeric + 3 one-hot columns, no bias column.
    assert values.shape[1] == 5
    # LinearModel-style standardisation: train mean 0, unit variance.
    assert abs(values[:, 0].mean()) < 1e-9
    assert abs(values[:, 0].std(ddof=0) - 1.0) < 1e-6


def test_scaler_is_fitted_on_training_rows_only():
    frame = _frame()
    transformer = preprocessing.build_preprocessor(frame, [SCALER])
    train = frame.iloc[:60]
    transformer.fit(train)
    scaler = transformer.named_transformers_["numeric"].named_steps["scale"]

    assert np.allclose(scaler.mean_, train[["a", "b"]].mean().to_numpy())


def test_unseen_category_does_not_break_transform():
    frame = _frame()
    transformer = preprocessing.build_preprocessor(frame, [ENCODER])
    transformer.fit(frame)
    unseen = pd.DataFrame({"a": [0.5], "b": [0.1], "cat": ["brand-new"]})

    matrix = transformer.transform(unseen)
    assert np.asarray(matrix).shape[0] == 1


def test_ordinal_encoder_maps_unknown_category_to_minus_one():
    frame = _frame()
    transformer = preprocessing.build_preprocessor(
        frame, [PreprocessingStep(category="encoder", component="OrdinalEncoder")]
    )
    transformer.fit(frame)
    unseen = pd.DataFrame({"a": [0.5], "b": [0.1], "cat": ["brand-new"]})
    encoded = transformer.named_transformers_["categorical"].named_steps["encode"]

    assert encoded.transform(unseen[["cat"]].to_numpy())[0, 0] == -1


def test_without_a_scaler_numeric_values_are_not_standardised():
    frame = _frame()
    transformer = preprocessing.build_preprocessor(frame, [])
    values = np.asarray(transformer.fit_transform(frame), dtype=float)

    assert abs(values[:, 0].mean() - frame["a"].mean()) < 1e-6


def test_layout_records_skipped_encoder_when_no_categorical_exists():
    frame = _frame().drop(columns=["cat"])
    layout = preprocessing.plan_preprocessing(frame, [ENCODER])

    assert layout.encoder is None
    assert layout.numeric_columns == ["a", "b"]
    assert any("skipped" in note for note in layout.notes)


def test_layout_uses_registry_default_encoder_when_plan_omits_one():
    frame = _frame()
    layout = preprocessing.plan_preprocessing(frame, [])

    assert layout.encoder == "OrdinalEncoder"
    assert any("no encoder was planned" in note for note in layout.notes)


def test_transform_columns_converts_datetime_and_bool():
    frame = pd.DataFrame(
        {
            "when": pd.date_range("2024-01-01", periods=4, freq="D"),
            "flag": [True, False, True, False],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    result = preprocessing.transform_columns(frame, datetime_columns=["when"])

    assert result.transformed["when"] == "datetime -> epoch seconds"
    assert result.transformed["flag"] == "bool -> int8"
    assert pd.api.types.is_float_dtype(result.frame["when"])
    assert result.frame["when"].is_monotonic_increasing


def test_untransformed_datetime_column_is_rejected():
    frame = pd.DataFrame(
        {"when": pd.date_range("2024-01-01", periods=4), "value": [1.0, 2.0, 3.0, 4.0]}
    )
    with pytest.raises(InvalidPlanError, match="not transformed"):
        preprocessing.build_preprocessor(frame, [])


def test_preprocessor_feature_names_are_reported():
    frame = _frame()
    transformer = preprocessing.build_preprocessor(frame, [ENCODER])
    transformer.fit(frame)
    names = preprocessing.preprocessor_feature_names(transformer)

    assert "a" in names
    assert any(name.startswith("cat_") for name in names)
