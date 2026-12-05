"""Preprocessing construction: column transforms, imputation, scaling, encoding.

The output is a scikit-learn ``ColumnTransformer`` that is always fitted *inside*
the pipeline on the training rows only. Nothing here calls ``fit``: the CV fold
or the final training fit does, so a test row can never influence an imputer
statistic, a scaler mean or an encoder's categories.

Supported steps, matching ``schemas.PreprocessingStep``:

- encoder: ``OneHotEncoder`` or ``OrdinalEncoder`` (registry-validated params);
- scaler: ``MinMaxScaler``, ``RobustScaler`` or ``StandardScaler``;
- missing-value imputation is always applied per column kind (median for
  numeric, most frequent for categorical), including all-missing columns;
- column transformations convert datetimes to epoch seconds and booleans to
  integers before they reach the transformer.

Numeric columns are scaled only when the plan asks for a scaler — a tree model
does not need it. Categorical columns are always encoded, because no estimator
accepts strings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .. import config, registry
from ..errors import InvalidPlanError
from ..schemas import PreprocessingStep

__all__ = [
    "ColumnTransformResult",
    "PreprocessingLayout",
    "build_preprocessor",
    "describe_preprocessing",
    "plan_preprocessing",
    "preprocessor_feature_names",
    "transform_columns",
]


@dataclass(frozen=True)
class ColumnTransformResult:
    frame: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    transformed: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PreprocessingLayout:
    """Which columns go through which transformer, and which steps were used."""

    numeric_columns: list[str]
    categorical_columns: list[str]
    encoder: str | None
    encoder_params: dict[str, Any]
    scaler: str | None
    scaler_params: dict[str, Any]
    notes: list[str] = field(default_factory=list)


def transform_columns(
    frame: pd.DataFrame, *, datetime_columns: Sequence[str] = ()
) -> ColumnTransformResult:
    """Apply per-row column transforms; safe to fit outside a train/test split."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("column transformation needs a pandas DataFrame")
    output = frame.copy()
    notes: list[str] = []
    transformed: dict[str, str] = {}
    hinted = set(datetime_columns)

    for name in output.columns:
        series = output[name]
        if pd.api.types.is_datetime64_any_dtype(series) or name in hinted:
            output[name] = _datetime_seconds(series)
            transformed[name] = "datetime -> epoch seconds"
            continue
        if pd.api.types.is_bool_dtype(series):
            output[name] = series.astype("int8")
            transformed[name] = "bool -> int8"
            continue
        if isinstance(series.dtype, pd.CategoricalDtype):
            output[name] = series.astype(object)
            transformed[name] = "category -> object"
    if transformed:
        notes.append(
            "column transformations: "
            + ", ".join(f"{name} ({kind})" for name, kind in transformed.items())
        )
    return ColumnTransformResult(frame=output, notes=notes, transformed=transformed)


def plan_preprocessing(
    frame: pd.DataFrame, steps: Sequence[PreprocessingStep]
) -> PreprocessingLayout:
    """Resolve the plan's encoder and scaler against the frame's column kinds."""
    numeric, categorical = _column_kinds(frame)
    encoder_step = None
    scaler_step = None
    notes: list[str] = []

    for step in steps:
        if step.category == "encoder":
            if encoder_step is None:
                encoder_step = step
            else:
                notes.append(
                    f"additional encoder '{step.component}' ignored; one encoder is applied"
                )
        elif step.category == "scaler":
            if scaler_step is None:
                scaler_step = step
            else:
                notes.append(
                    f"additional scaler '{step.component}' ignored; one scaler is applied"
                )
        else:
            raise InvalidPlanError(
                f"'{step.category}' is not a preprocessing category in this engine"
            )

    if not numeric and not categorical:
        raise InvalidPlanError("the dataset has no usable feature columns")

    encoder = encoder_step.component if encoder_step else None
    encoder_params = dict(encoder_step.params) if encoder_step else {}
    if categorical and encoder is None:
        cardinality = int(
            max((frame[name].nunique(dropna=True) for name in categorical), default=0)
        )
        encoder, reason = registry.default_encoder(cardinality)
        encoder_params = {}
        notes.append(f"no encoder was planned; {encoder} used ({reason})")
    if not categorical and encoder is not None:
        notes.append(f"encoder '{encoder}' skipped: no categorical feature to encode")
        encoder = None
        encoder_params = {}
    if not numeric and scaler_step is not None:
        notes.append(f"scaler '{scaler_step.component}' skipped: no numeric feature to scale")

    scaler = scaler_step.component if scaler_step and numeric else None
    scaler_params = dict(scaler_step.params) if scaler_step and numeric else {}
    return PreprocessingLayout(
        numeric_columns=numeric,
        categorical_columns=categorical,
        encoder=encoder,
        encoder_params=encoder_params,
        scaler=scaler,
        scaler_params=scaler_params,
        notes=notes,
    )


def build_preprocessor(
    frame: pd.DataFrame,
    steps: Sequence[PreprocessingStep],
    *,
    numeric_impute: str | None = None,
    categorical_impute: str | None = None,
) -> ColumnTransformer:
    """Build (never fit) the column transformer for ``frame``."""
    layout = plan_preprocessing(frame, steps)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if layout.numeric_columns:
        numeric_steps: list[tuple[str, Any]] = [
            (
                "impute",
                SimpleImputer(
                    strategy=numeric_impute or config.NUMERIC_IMPUTE_STRATEGY,
                    keep_empty_features=True,
                ),
            )
        ]
        if layout.scaler:
            numeric_steps.append(
                (
                    "scale",
                    registry.build_component(
                        "scaler", layout.scaler, params=layout.scaler_params
                    ),
                )
            )
        transformers.append(
            ("numeric", Pipeline(numeric_steps), list(layout.numeric_columns))
        )

    if layout.categorical_columns and layout.encoder:
        encoder = registry.build_component(
            "encoder",
            layout.encoder,
            params=_encoder_params(layout.encoder, layout.encoder_params),
        )
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy=categorical_impute
                                or config.CATEGORICAL_IMPUTE_STRATEGY,
                                keep_empty_features=True,
                            ),
                        ),
                        ("encode", encoder),
                    ]
                ),
                list(layout.categorical_columns),
            )
        )

    if not transformers:  # pragma: no cover - plan_preprocessing guards this
        raise InvalidPlanError("preprocessing produced no transformer")

    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def describe_preprocessing(
    frame: pd.DataFrame, steps: Sequence[PreprocessingStep]
) -> dict[str, Any]:
    """The selected preprocessing components, for execution diagnostics."""
    layout = plan_preprocessing(frame, steps)
    return {
        "encoder": layout.encoder,
        "encoder_params": dict(layout.encoder_params),
        "scaler": layout.scaler,
        "scaler_params": dict(layout.scaler_params),
        "n_numeric": len(layout.numeric_columns),
        "n_categorical": len(layout.categorical_columns),
        "numeric_columns": list(layout.numeric_columns),
        "categorical_columns": list(layout.categorical_columns),
        "notes": list(layout.notes),
    }


def preprocessor_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Output feature names, or an empty list when the transformer cannot name them."""
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:  # pragma: no cover - defensive; sklearn names these reliably
        return []


# --- Internals ------------------------------------------------------------------


def _column_kinds(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for name in frame.columns:
        series = frame[name]
        if pd.api.types.is_datetime64_any_dtype(series):
            raise InvalidPlanError(
                f"datetime column '{name}' was not transformed before preprocessing"
            )
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric.append(str(name))
        else:
            categorical.append(str(name))
    return numeric, categorical


def _encoder_params(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fill the constructor defaults each encoder needs to accept unseen data."""
    values = dict(params)
    if name == "OneHotEncoder":
        values.setdefault("handle_unknown", "ignore")
        values.setdefault("sparse_output", False)
        if (
            values.get("handle_unknown") == "infrequent_if_exist"
            and "min_frequency" not in values
            and "max_categories" not in values
        ):
            values["min_frequency"] = 1
    elif name == "OrdinalEncoder":
        values.setdefault("handle_unknown", "use_encoded_value")
        if values["handle_unknown"] == "use_encoded_value":
            values.setdefault("unknown_value", -1)
            values.setdefault("encoded_missing_value", -1)
        else:
            values.pop("unknown_value", None)
    return values


def _datetime_seconds(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    numeric = parsed.astype("int64").astype("float64")
    numeric[parsed.isna().to_numpy()] = np.nan
    return pd.Series(numeric / 1_000_000_000.0, index=series.index, name=series.name)
