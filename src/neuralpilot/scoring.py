"""Multi-objective scoring of one measured attempt (§4.4, §5.5).

    score = w_acc·accuracy_norm + w_lat·(1 − latency_norm) + w_interp·interp_norm

The weights come from the Requirement Understanding Agent and are normalized
(``ConstraintWeights.normalized``) so the three always sum to one. Every term
is a pure function of measured values — no LLM, no randomness — so the same
attempt scores the same way in every iteration and every run.

- ``accuracy_norm`` maps the primary metric into [0, 1]. Accuracy, balanced
  accuracy, weighted/macro F1, ROC AUC and R² are already on that scale and
  are clipped (a negative R² scores 0). Error metrics (RMSE, MAE) use
  ``1 / (1 + value)``: zero error scores 1 and the score decreases
  monotonically, bounded below by 0.
- ``latency_norm`` is ms per 1,000 predicted rows divided by the fixed
  reference ``config.LATENCY_REFERENCE_MS_PER_1K``, so scores are comparable
  across iterations and runs. It is deliberately not clamped: a latency above
  the reference makes the latency term negative, and two attempts stay
  correctly ordered.
- ``interp_norm`` is looked up in ``config.INTERPRETABILITY_TABLE`` by the
  interpretability class the registry records for the model family
  (``linear``/``tree`` 1.0 down to ``deep`` 0.1).

The composite score is not clamped either; a negative score is the honest
result of an extremely slow model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from . import config, registry
from .schemas import ConstraintWeights

__all__ = [
    "MAXIMIZE_METRICS",
    "MINIMIZE_METRICS",
    "ScoreBreakdown",
    "accuracy_norm",
    "composite_score",
    "interpretability_class",
    "interpretability_norm",
    "latency_norm",
]

MAXIMIZE_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "f1_weighted",
    "f1_macro",
    "roc_auc",
    "r2",
)
MINIMIZE_METRICS = ("rmse", "mae")


@dataclass(frozen=True)
class ScoreBreakdown:
    """One attempt's score plus the normalized terms it was built from."""

    composite_score: float
    accuracy_norm: float
    latency_norm: float
    interp_norm: float
    weights: ConstraintWeights

    def to_dict(self) -> dict[str, object]:
        return {
            "composite_score": float(self.composite_score),
            "accuracy_norm": float(self.accuracy_norm),
            "latency_norm": float(self.latency_norm),
            "interp_norm": float(self.interp_norm),
            "constraint_weights": self.weights.model_dump(),
        }


def accuracy_norm(primary_metric: str, value: float) -> float:
    """Map the primary metric onto [0, 1] (higher is better)."""
    number = float(value)
    if primary_metric in MAXIMIZE_METRICS:
        return _clamp(number)
    if primary_metric in MINIMIZE_METRICS:
        # Zero error scores 1; the transform is monotone and non-negative.
        return 1.0 / (1.0 + max(number, 0.0))
    known = ", ".join(MAXIMIZE_METRICS + MINIMIZE_METRICS)
    raise ValueError(f"unknown primary metric '{primary_metric}' (known: {known})")


def latency_norm(latency_ms_per_1k: float) -> float:
    """Latency against the fixed reference; not clamped (see module docstring)."""
    reference = float(config.LATENCY_REFERENCE_MS_PER_1K)
    if reference <= 0:
        raise ValueError("config.LATENCY_REFERENCE_MS_PER_1K must be positive")
    return max(float(latency_ms_per_1k), 0.0) / reference


def interpretability_class(model_family: str) -> str:
    """Interpretability class the registry records for the model family.

    A registered family without a class is treated as ``deep``: the most
    conservative classification, so it cannot claim an explainability score.
    """
    spec = registry.get_component("model_family", model_family)
    return spec.interpretability or "deep"


def interpretability_norm(model_family: str) -> float:
    """Configured score of the family's interpretability class (0.0 if unknown)."""
    class_name = interpretability_class(model_family)
    return float(config.INTERPRETABILITY_TABLE.get(class_name, 0.0))


def composite_score(
    *,
    primary_metric: str,
    primary_value: float,
    latency_ms_per_1k: float,
    model_family: str,
    weights: ConstraintWeights | Mapping[str, float] | None = None,
) -> ScoreBreakdown:
    """Score an attempt whose primary metric, latency and family are measured."""
    resolved = _weights(weights)
    accuracy = accuracy_norm(primary_metric, primary_value)
    latency = latency_norm(latency_ms_per_1k)
    interp = interpretability_norm(model_family)
    score = (
        resolved.accuracy * accuracy
        + resolved.latency * (1.0 - latency)
        + resolved.interpretability * interp
    )
    return ScoreBreakdown(
        composite_score=float(score),
        accuracy_norm=float(accuracy),
        latency_norm=float(latency),
        interp_norm=float(interp),
        weights=resolved,
    )


def _weights(
    weights: ConstraintWeights | Mapping[str, float] | None,
) -> ConstraintWeights:
    if weights is None:
        return ConstraintWeights().normalized()
    if isinstance(weights, ConstraintWeights):
        return weights.normalized()
    return ConstraintWeights(**dict(weights)).normalized()


def _clamp(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))
