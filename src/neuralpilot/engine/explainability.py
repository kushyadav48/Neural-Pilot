"""SHAP explanations for a fitted pipeline, on demand.

Explanations are only produced when the caller asks for them (a user request, or
an interpretability constraint that made them mandatory). The transform part of
the pipeline produces the model's input matrix; the SHAP explainer then works on
that matrix and its feature names, so one-hot categories and engineered features
are attributed individually.

Tree models use ``shap.TreeExplainer`` (exact, fast); linear models use
``shap.LinearExplainer``. Anything else falls back to the model's own
feature-importance or coefficient magnitude, recorded with the reason SHAP was
not applicable. An explainer failure never fails the run: it is returned as an
unavailable explanation with the error text, and the runner records it.

Explanations are always computed on a seeded, bounded sample, so a large
holdout cannot make them slow or non-reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .. import config

__all__ = ["ShapExplanation", "explain_pipeline"]


@dataclass(frozen=True)
class ShapExplanation:
    """A bounded explanation summary; ``available`` is False when SHAP failed."""

    available: bool
    method: str
    top_features: list[dict[str, Any]] = field(default_factory=list)
    n_samples: int = 0
    n_features: int = 0
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    def to_summary(self) -> dict[str, Any] | None:
        if not self.available and not self.top_features:
            return None
        return {
            "method": self.method,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "top_features": list(self.top_features),
            "notes": list(self.notes),
            "error": self.error,
        }


def explain_pipeline(
    pipeline: Any,
    features: pd.DataFrame,
    *,
    problem_type: str,
    max_rows: int | None = None,
    background_rows: int | None = None,
    seed: int = config.SEED,
    top_n: int = config.SHAP_TOP_FEATURES,
) -> ShapExplanation:
    """Explain a fitted pipeline's predictions on a seeded sample."""
    limit = config.SHAP_MAX_ROWS if max_rows is None else int(max_rows)
    if limit <= 0 or len(features) == 0:
        return ShapExplanation(
            available=False, method="none", notes=["explainability is disabled or empty"]
        )

    sample = _sample(features, limit, seed)
    try:
        transformed = _transform(pipeline, sample)
        model = pipeline[-1]
        names = _feature_names(pipeline, transformed)
        values = _shap_values(model, transformed, background_rows, seed)
    except Exception as exc:  # noqa: BLE001 - an explanation is diagnostic, not critical
        return _native_importance(pipeline, sample, error=f"{type(exc).__name__}: {exc}")

    importance = _mean_absolute(values)
    if importance.shape[0] != len(names):
        names = [f"feature_{index}" for index in range(importance.shape[0])]
    order = np.argsort(importance)[::-1][: max(1, int(top_n))]
    top = [
        {"feature": str(names[index]), "mean_abs_shap": float(importance[index])}
        for index in order
    ]
    return ShapExplanation(
        available=True,
        method="shap",
        top_features=top,
        n_samples=int(len(sample)),
        n_features=int(importance.shape[0]),
        notes=[f"SHAP values from {len(sample)} sampled row(s)"],
    )


# --- Internals ------------------------------------------------------------------


def _sample(features: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(features) <= limit:
        return features.reset_index(drop=True)
    return features.sample(n=limit, random_state=int(seed)).reset_index(drop=True)


def _transform(pipeline: Any, features: pd.DataFrame) -> np.ndarray:
    transformer = pipeline[:-1]
    if transformer is None or len(transformer.steps) == 0:  # pragma: no cover
        values = features.to_numpy()
    else:
        values = transformer.transform(features)
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=float)


def _feature_names(pipeline: Any, transformed: np.ndarray) -> list[str]:
    try:
        names = pipeline[:-1].get_feature_names_out()
    except Exception:  # noqa: BLE001 - names are cosmetic; positions are not
        names = [f"feature_{index}" for index in range(transformed.shape[1])]
    return [str(name) for name in names]


def _shap_values(
    model: Any,
    transformed: np.ndarray,
    background_rows: int | None,
    seed: int,
) -> Any:
    import shap

    background_limit = min(
        int(background_rows or config.SHAP_BACKGROUND_ROWS), len(transformed)
    )
    background = shap.sample(transformed, background_limit, random_state=seed)
    class_name = type(model).__name__.lower()
    is_tree = (
        "forest" in class_name
        or "tree" in class_name
        or "boost" in class_name
        or hasattr(model, "get_booster")
        or hasattr(model, "get_feature_importance")
    )
    if is_tree:
        explainer = shap.TreeExplainer(model)
        return explainer.shap_values(transformed)
    if "linear" in class_name or hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, background)
        return explainer.shap_values(transformed)
    raise ValueError(f"no SHAP explainer is supported for {type(model).__name__}")


def _mean_absolute(values: Any) -> np.ndarray:
    if isinstance(values, list):
        stacked = np.stack([np.abs(np.asarray(item, dtype=float)) for item in values])
        return stacked.mean(axis=0).mean(axis=0)
    array = np.asarray(values, dtype=float)
    if array.ndim == 3:  # (samples, features, classes)
        array = np.abs(array).mean(axis=2)
    return np.abs(array).mean(axis=0)


def _native_importance(
    pipeline: Any, sample: pd.DataFrame, *, error: str
) -> ShapExplanation:
    """Model-native importance when SHAP cannot explain this estimator."""
    model = pipeline[-1]
    try:
        names = _feature_names(pipeline, np.zeros((len(sample), 1)))
        if hasattr(model, "feature_importances_"):
            raw = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            raw = np.abs(np.asarray(model.coef_, dtype=float))
            raw = raw.reshape(-1, raw.shape[-1]).mean(axis=0)
        else:
            return ShapExplanation(
                available=False,
                method="none",
                error=error,
                notes=["SHAP failed and the model exposes no native importance"],
            )
        if len(raw) != len(names):
            names = [f"feature_{index}" for index in range(len(raw))]
        total = float(raw.sum())
        normalised = raw / total if total > 0 else raw
        order = np.argsort(normalised)[::-1][: config.SHAP_TOP_FEATURES]
        top = [
            {"feature": str(names[index]), "mean_abs_shap": float(normalised[index])}
            for index in order
        ]
    except Exception as exc:  # noqa: BLE001
        return ShapExplanation(
            available=False,
            method="none",
            error=f"{error}; native importance also failed: {exc}",
        )
    return ShapExplanation(
        available=False,
        method="native_importance",
        top_features=top,
        n_samples=int(len(sample)),
        n_features=int(len(raw)),
        notes=["SHAP unavailable; native feature importance reported instead"],
        error=error,
    )
