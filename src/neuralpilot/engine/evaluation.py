"""Metric computation, CV scoring and latency measurement.

Classification reports accuracy, balanced accuracy, weighted F1 and macro F1, and
ROC AUC when scores are available. Regression reports R², RMSE and MAE. The
primary metric is chosen deterministically: ``f1_weighted`` normally,
``f1_macro`` when the target is imbalanced (macro F1 weights the rare class
equally, which weighted F1 hides), and ``r2`` for regression.

Every metric is computed on rows the model did not fit on — CV folds or the
holdout. A metric that is undefined for a fold (one class in a validation split,
one row) is omitted, never faked with a zero. A fold that fails to fit raises
``TrainingError``; scoring errors are not swallowed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from .. import config
from ..errors import TrainingError
from ..schemas import MetricSummary, ProblemType

__all__ = [
    "CLASSIFICATION_METRICS",
    "REGRESSION_METRICS",
    "compute_metrics",
    "cross_validate_pipeline",
    "evaluate_fitted",
    "latency_ms_per_1k",
    "metric_direction",
    "predict_scores",
    "resolve_primary_metric",
]

CLASSIFICATION_METRICS = ("accuracy", "balanced_accuracy", "f1_weighted", "f1_macro")
REGRESSION_METRICS = ("r2", "rmse", "mae")
_MINIMIZE = frozenset({"rmse", "mae"})


def resolve_primary_metric(
    problem_type: ProblemType,
    *,
    class_distribution: dict[str, int] | None = None,
    minority_share: float | None = None,
) -> str:
    """The metric a run is selected on, from the task and the class balance."""
    if problem_type == "regression":
        return "r2"
    if problem_type != "classification":
        raise ValueError(f"unsupported problem type '{problem_type}'")
    if minority_share is None and class_distribution:
        counts = [int(value) for value in class_distribution.values() if value > 0]
        if len(counts) >= 2:
            minority_share = min(counts) / sum(counts)
    if minority_share is not None and minority_share < config.IMBALANCE_MINORITY_SHARE:
        return "f1_macro"
    return "f1_weighted"


def metric_direction(metric: str) -> str:
    """``"minimize"`` for error metrics, ``"maximize"`` otherwise."""
    return "minimize" if metric in _MINIMIZE else "maximize"


def compute_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    problem_type: ProblemType,
    y_score: Any | None = None,
) -> dict[str, float]:
    """Metrics for one prediction set; undefined metrics are omitted."""
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if len(truth) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    if len(truth) == 0:
        return {}

    if problem_type == "classification":
        return _classification_metrics(truth, predicted, y_score)
    if problem_type == "regression":
        return _regression_metrics(truth.astype(float), predicted.astype(float))
    raise ValueError(f"unsupported problem type '{problem_type}'")


def cross_validate_pipeline(
    build_pipeline: Callable[[], Any],
    features: pd.DataFrame,
    target: pd.Series,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    problem_type: ProblemType,
) -> dict[str, MetricSummary]:
    """Fit one fresh pipeline per fold and summarise its metrics."""
    if not folds:
        raise TrainingError("cross-validation needs at least one fold")
    collected: dict[str, list[float]] = {}
    for fold_index, (train_pos, val_pos) in enumerate(folds):
        pipeline = build_pipeline()
        try:
            pipeline.fit(
                features.iloc[train_pos].reset_index(drop=True),
                target.iloc[train_pos].reset_index(drop=True),
            )
            predictions = pipeline.predict(
                features.iloc[val_pos].reset_index(drop=True)
            )
        except Exception as exc:
            raise TrainingError(
                f"cross-validation fold {fold_index + 1} failed: {type(exc).__name__}: {exc}",
                details={"fold": fold_index + 1, "n_folds": len(folds)},
            ) from exc
        scores = predict_scores(
            pipeline, features.iloc[val_pos].reset_index(drop=True), problem_type
        )
        metrics = compute_metrics(
            target.iloc[val_pos].to_numpy(),
            predictions,
            problem_type=problem_type,
            y_score=scores,
        )
        for name, value in metrics.items():
            collected.setdefault(name, []).append(float(value))

    summaries: dict[str, MetricSummary] = {}
    for name, values in collected.items():
        if not values:  # pragma: no cover - defensive
            continue
        summaries[name] = MetricSummary(
            mean=float(np.mean(values)),
            std=float(np.std(values)),
            folds=[float(value) for value in values],
        )
    return summaries


def evaluate_fitted(
    pipeline: Any,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    problem_type: ProblemType,
) -> dict[str, float]:
    """Score a fitted pipeline on unseen rows."""
    predictions = pipeline.predict(features)
    scores = predict_scores(pipeline, features, problem_type)
    return compute_metrics(
        target.to_numpy(), predictions, problem_type=problem_type, y_score=scores
    )


def predict_scores(
    pipeline: Any, features: pd.DataFrame, problem_type: ProblemType
) -> np.ndarray | None:
    """Probabilities for classification (positive class for binary), else None."""
    if problem_type != "classification":
        return None
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        probabilities = np.asarray(pipeline.predict_proba(features))
    except Exception:  # noqa: BLE001 - a model without probabilities is still valid
        return None
    if probabilities.ndim == 2 and probabilities.shape[1] == 2:
        return probabilities[:, 1]
    return probabilities


def latency_ms_per_1k(
    pipeline: Any,
    features: pd.DataFrame,
    *,
    sample_rows: int = config.LATENCY_SAMPLE_ROWS,
    repeats: int = config.LATENCY_REPEATS,
) -> float:
    """Median prediction latency normalised to 1,000 rows."""
    if len(features) == 0:
        return 0.0
    sample = features.iloc[: min(int(sample_rows), len(features))]
    if len(sample) < 2:
        return 0.0
    import time

    timings: list[float] = []
    for _ in range(max(1, int(repeats))):
        started = time.perf_counter()
        pipeline.predict(sample)
        timings.append(time.perf_counter() - started)
    median_seconds = float(np.median(timings))
    return float(median_seconds * 1000.0 * (1000.0 / len(sample)))


# --- Metric families ------------------------------------------------------------


def _classification_metrics(
    truth: np.ndarray, predicted: np.ndarray, y_score: Any | None
) -> dict[str, float]:
    labels = np.unique(np.concatenate([truth, predicted]))
    values: dict[str, float] = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "f1_weighted": float(
            f1_score(truth, predicted, average="weighted", zero_division=0)
        ),
        "f1_macro": float(f1_score(truth, predicted, average="macro", zero_division=0)),
    }
    if y_score is not None and len(labels) >= 2:
        try:
            if len(labels) == 2:
                scores = np.asarray(y_score)
                if scores.ndim == 2:
                    scores = scores[:, -1]
                values["roc_auc"] = float(roc_auc_score(truth, scores))
            else:
                scores = np.asarray(y_score)
                if scores.ndim == 2:
                    values["roc_auc"] = float(
                        roc_auc_score(
                            truth,
                            scores,
                            multi_class="ovr",
                            average="weighted",
                            labels=labels,
                        )
                    )
        except ValueError:
            # ROC AUC is undefined for this fold (e.g. a missing class); omit it.
            pass
    return _finite(values)


def _regression_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    values: dict[str, float] = {
        "rmse": float(np.sqrt(mean_squared_error(truth, predicted))),
        "mae": float(mean_absolute_error(truth, predicted)),
    }
    if len(truth) >= 2:
        values["r2"] = float(r2_score(truth, predicted))
    return _finite(values)


def _finite(values: dict[str, float]) -> dict[str, float]:
    return {
        name: float(value)
        for name, value in values.items()
        if np.isfinite(value)
    }
