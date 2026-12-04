"""Deterministic verification of a plan before it is executed.

Every check is a pure function of the plan and the data it will run on: no LLM
judgement, no randomness, no mutation of the frame. Failures stop the plan;
warnings are recorded on the result and never block execution.

Failures:

- the target column is missing from the dataset, or has no values at all;
- a classification target has fewer than two classes, or a regression target is
  not numeric (or has a single distinct value);
- the target's missing share exceeds ``config.TARGET_MISSING_BLOCK_PCT``;
- a resolved pipeline component's parameters are invalid.

Warnings:

- class imbalance, measured from the target's class counts;
- more features than rows / 10;
- component fallbacks, feature-engineering steps that were skipped, and an
  encoder that is configured for a dataset with no categorical feature.

Component names are never rejected for being unknown: they are resolved through
``registry``, substituted deterministically and listed in ``fallbacks``.
"""

from __future__ import annotations

import pandas as pd

from . import config
from .registry import (
    resolve_feature_engineering,
    resolve_plan_components,
    validate_component_params,
)
from .schemas import PlanSpec, ProblemType, VerificationResult

__all__ = ["verify_plan"]


def verify_plan(
    plan: PlanSpec,
    frame: pd.DataFrame,
    *,
    problem_type: ProblemType,
    target_column: str,
) -> VerificationResult:
    """Check ``plan`` against ``frame``; deterministic for equal inputs."""
    if problem_type not in ("classification", "regression"):
        raise ValueError(f"unsupported problem type '{problem_type}'")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("plan verification needs a pandas DataFrame")

    failures: list[str] = []
    warnings: list[str] = []
    fallbacks: list[dict] = []

    target = _check_target(frame, target_column, problem_type, failures)
    if target is not None:
        _check_target_missing(target, target_column, failures)
        if problem_type == "classification":
            _check_class_imbalance(target, target_column, warnings)
    _check_feature_ratio(frame, target_column, warnings)

    n_unique = _categorical_cardinality(frame, target_column)
    resolved, plan_fallbacks = resolve_plan_components(
        plan, n_unique=n_unique, problem_type=problem_type
    )
    fallbacks.extend(plan_fallbacks)
    warnings.extend(
        f"component fallback ({record['category']}): requested '{record['requested']}'"
        f" -> '{record['selected']}' ({record['reason']})"
        for record in plan_fallbacks
    )

    for step in resolved.preprocessing:
        for problem in validate_component_params(step.category, step.component, step.params):
            failures.append(
                f"invalid {step.category} parameters for '{step.component}': {problem}"
            )
        if step.category == "encoder" and n_unique == 0:
            warnings.append(
                f"encoder '{step.component}' is configured but the dataset has no "
                "categorical feature to encode"
            )

    feature_engineering = resolve_feature_engineering(resolved.feature_engineering)
    warnings.extend(feature_engineering.warnings)
    failures.extend(feature_engineering.errors)

    return VerificationResult(
        passed=not failures,
        failures=failures,
        warnings=warnings,
        fallbacks=fallbacks,
    )


# --- Target checks -------------------------------------------------------------


def _check_target(
    frame: pd.DataFrame,
    target_column: str,
    problem_type: ProblemType,
    failures: list[str],
) -> pd.Series | None:
    """Existence, presence and task-compatible values; returns the column."""
    if target_column not in frame.columns:
        failures.append(f"target column '{target_column}' is not present in the dataset")
        return None

    target = frame[target_column]
    present = target.dropna()
    if present.empty:
        failures.append(f"target column '{target_column}' has no values")
        return None

    distinct = int(present.nunique())
    if problem_type == "classification":
        if distinct < 2:
            failures.append(
                f"classification target '{target_column}' has {distinct} unique class(es); "
                "at least 2 are required"
            )
    else:
        if distinct < 2:
            failures.append(
                f"regression target '{target_column}' has {distinct} distinct value(s); "
                "there is nothing to predict"
            )
        if not _is_numeric(target):
            failures.append(
                f"regression target '{target_column}' is not numeric "
                f"(dtype '{target.dtype}')"
            )
    return target


def _check_target_missing(
    target: pd.Series, target_column: str, failures: list[str]
) -> None:
    missing_pct = float(target.isna().mean() * 100.0)
    if missing_pct > config.TARGET_MISSING_BLOCK_PCT:
        failures.append(
            f"target '{target_column}' has {missing_pct:.1f}% missing values, above the "
            f"permitted {config.TARGET_MISSING_BLOCK_PCT:g}%"
        )


def _check_class_imbalance(
    target: pd.Series, target_column: str, warnings: list[str]
) -> None:
    present = target.dropna()
    if int(present.nunique()) < 2:
        return
    counts = present.value_counts()
    ratio = float(counts.max() / counts.min())
    minority_share = float(counts.min() / counts.sum())
    if (
        ratio >= config.CLASS_IMBALANCE_WARN_RATIO
        or minority_share < config.IMBALANCE_MINORITY_SHARE
    ):
        warnings.append(
            f"classes in '{target_column}' are imbalanced ({ratio:.1f}:1, "
            f"minority {minority_share:.1%})"
        )


# --- Dataset-shape checks ------------------------------------------------------


def _check_feature_ratio(
    frame: pd.DataFrame, target_column: str, warnings: list[str]
) -> None:
    n_rows = int(len(frame))
    n_features = int(frame.shape[1]) - (1 if target_column in frame.columns else 0)
    if n_rows and n_features > n_rows / 10:
        warnings.append(
            f"{n_features} feature(s) for {n_rows} row(s); the feature-to-row ratio "
            "exceeds 1:10"
        )


def _categorical_cardinality(frame: pd.DataFrame, target_column: str) -> int:
    """Widest categorical feature, excluding the target; 0 when there is none."""
    cardinality = 0
    for name in frame.columns:
        if name == target_column:
            continue
        series = frame[name]
        if _is_categorical(series):
            cardinality = max(cardinality, int(series.nunique(dropna=True)))
    return cardinality


def _is_categorical(series: pd.Series) -> bool:
    return bool(
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    )


def _is_numeric(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )
