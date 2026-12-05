"""Hard and soft constraint checks on one measured attempt (§5.7).

Every compared value is measured by the engine; a constraint is never
evaluated against a number supplied by an LLM.

| Constraint | Measured value |
| --- | --- |
| `min_primary_metric` | the holdout primary metric, else its CV mean |
| `max_latency_ms_per_1k` | ms per 1,000 predicted rows |
| `max_train_seconds` | fit seconds plus HPO seconds |
| `max_model_mb` | saved model bytes / 1 MiB |
| `interpretability` | the family's registry interpretability class |
| `max_cv_std` | the primary metric's CV standard deviation |

A limit that was not measured fails with that explanation instead of
counting as a pass. ``glass_box`` requires a class in
``config.GLASS_BOX_CLASSES``; ``explainable`` accepts any class except
``deep`` (SHAP can explain trees, linear models and ensembles; not a deep
network). Hard constraints decide feasibility; soft ones are reported only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import config, scoring
from ..schemas import AttemptResult, Constraint, ConstraintResult

__all__ = [
    "check_constraint",
    "check_constraints",
    "closest_per_violation",
    "feasible",
    "measured_value",
    "violations",
]

_LABELS = {
    "min_primary_metric": "primary metric",
    "max_latency_ms_per_1k": "latency ms per 1k rows",
    "max_train_seconds": "training time (s)",
    "max_model_mb": "model size (MB)",
    "max_cv_std": "CV standard deviation",
}


def measured_value(
    name: str,
    attempt: AttemptResult,
    *,
    model_family: str,
    metrics: Mapping[str, float] | None = None,
) -> float | str | None:
    """The measured value a constraint compares, or None when not measured.

    ``metrics`` are the attempt's holdout metrics; the CV mean is the
    fallback for the metric floor so the check still works on a candidate
    that was only cross-validated.
    """
    if name == "min_primary_metric":
        if metrics and attempt.primary_metric in metrics:
            return float(metrics[attempt.primary_metric])
        summary = attempt.cv.get(attempt.primary_metric)
        return None if summary is None else float(summary.mean)
    if name == "max_latency_ms_per_1k":
        return float(attempt.resources.latency_ms_per_1k)
    if name == "max_train_seconds":
        return float(attempt.resources.train_s + attempt.resources.hpo_s)
    if name == "max_model_mb":
        if attempt.resources.model_bytes is None:
            return None
        return float(attempt.resources.model_bytes) / 1_048_576.0
    if name == "interpretability":
        return scoring.interpretability_class(model_family)
    if name == "max_cv_std":
        summary = attempt.cv.get(attempt.primary_metric)
        return None if summary is None else float(summary.std)
    raise ValueError(f"unknown constraint '{name}'")


def check_constraint(
    constraint: Constraint,
    attempt: AttemptResult,
    *,
    model_family: str,
    metrics: Mapping[str, float] | None = None,
) -> ConstraintResult:
    """Compare one constraint with its measured value."""
    measured = measured_value(
        constraint.name, attempt, model_family=model_family, metrics=metrics
    )
    if measured is None:
        passed = False
        explanation = f"{_label(constraint.name)} was not measured for this attempt"
    elif constraint.name == "interpretability":
        class_name = str(measured)
        if str(constraint.threshold) == "glass_box":
            passed = class_name in config.GLASS_BOX_CLASSES
            explanation = (
                f"interpretability class '{class_name}' is glass-box"
                if passed
                else f"interpretability class '{class_name}' is not glass-box"
            )
        else:
            passed = class_name != "deep"
            explanation = (
                f"interpretability class '{class_name}' is explainable"
                if passed
                else f"interpretability class '{class_name}' is not explainable"
            )
    elif constraint.name == "min_primary_metric":
        value = float(measured)
        limit = float(constraint.threshold)
        passed = value >= limit
        explanation = f"primary metric {value:.4g} >= {limit:.4g}"
    else:
        value = float(measured)
        limit = float(constraint.threshold)
        passed = value <= limit
        explanation = f"{_label(constraint.name)} {value:.4g} <= {limit:.4g}"
    return ConstraintResult(
        name=constraint.name,
        kind=constraint.kind,
        threshold=constraint.threshold,
        measured=measured,
        passed=passed,
        explanation=explanation,
    )


def check_constraints(
    constraints: Sequence[Constraint],
    attempt: AttemptResult,
    *,
    model_family: str,
    metrics: Mapping[str, float] | None = None,
) -> list[ConstraintResult]:
    """Check every constraint, in the user's order."""
    return [
        check_constraint(
            constraint, attempt, model_family=model_family, metrics=metrics
        )
        for constraint in constraints
    ]


def violations(results: Sequence[ConstraintResult]) -> list[ConstraintResult]:
    """Every failed check, hard or soft (soft ones never decide feasibility)."""
    return [result for result in results if not result.passed]


def feasible(results: Sequence[ConstraintResult]) -> bool:
    """True when every hard constraint passed; soft ones are reported only."""
    return all(result.passed for result in results if result.kind == "hard")


def closest_per_violation(
    entries: Sequence[tuple[str, Sequence[ConstraintResult]]],
) -> dict[str, dict[str, Any]]:
    """For each violated hard limit, the infeasible attempt closest to it.

    ``entries`` pairs an attempt label with its constraint results. Numeric
    limits use the smallest gap to the threshold; a string limit (or an
    unmeasured value) keeps the first attempt in the given order, so the
    result is deterministic.
    """
    closest: dict[str, dict[str, Any]] = {}
    for label, results in entries:
        for result in results:
            if result.passed or result.kind != "hard":
                continue
            gap = _gap(result)
            current = closest.get(result.name)
            if current is None or (gap is not None and current["gap"] is not None
                                   and gap < current["gap"]):
                closest[result.name] = {
                    "attempt": str(label),
                    "measured": result.measured,
                    "threshold": result.threshold,
                    "gap": gap,
                }
    return closest


def _gap(result: ConstraintResult) -> float | None:
    if result.measured is None or isinstance(result.measured, str):
        return None
    value = float(result.measured)
    if result.name == "min_primary_metric":
        return float(result.threshold) - value
    return value - float(result.threshold)


def _label(name: str) -> str:
    return _LABELS.get(name, name)
