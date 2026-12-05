"""Assemble a ``ValidationReport`` and the Pareto front (§4.4, §5.7).

``build_report`` scores one measured attempt with ``scoring``, checks its
constraint table with ``validation.constraints`` and returns the report the
Reflection Agent reads. The report is feasible when every hard constraint
passed; with no constraints it is always feasible.

``pareto_front`` finds the feasible attempts nobody beats on all three
objectives at once: higher CV score, lower latency and higher
interpretability. Infeasible attempts are excluded, and the ordering is
deterministic (CV mean descending, then latency, then signature).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .. import scoring
from ..schemas import (
    AttemptResult,
    AttemptSummary,
    BlockDiagnostics,
    Constraint,
    ConstraintWeights,
    ValidationReport,
)
from . import constraints as constraint_checks

__all__ = ["build_report", "is_dominated", "pareto_front"]


def build_report(
    *,
    attempt: AttemptResult,
    metrics: Mapping[str, float],
    model_family: str,
    weights: ConstraintWeights | Mapping[str, float] | None = None,
    constraints: Sequence[Constraint] = (),
    block_diagnostics: Sequence[BlockDiagnostics] = (),
) -> ValidationReport:
    """Score ``attempt`` and check it against ``constraints``."""
    breakdown = scoring.composite_score(
        primary_metric=attempt.primary_metric,
        primary_value=float(metrics.get(attempt.primary_metric, attempt.cv_score)),
        latency_ms_per_1k=attempt.resources.latency_ms_per_1k,
        model_family=model_family,
        weights=weights,
    )
    results = constraint_checks.check_constraints(
        constraints, attempt, model_family=model_family, metrics=metrics
    )
    return ValidationReport(
        composite_score=breakdown.composite_score,
        accuracy_norm=breakdown.accuracy_norm,
        latency_norm=breakdown.latency_norm,
        interp_norm=breakdown.interp_norm,
        raw_metrics=dict(metrics),
        per_block_diagnostics=list(block_diagnostics),
        primary_metric=attempt.primary_metric,
        latency_ms_per_1k=attempt.resources.latency_ms_per_1k,
        constraint_results=results,
        feasible=constraint_checks.feasible(results),
    )


def is_dominated(
    candidate: AttemptSummary, others: Sequence[AttemptSummary]
) -> bool:
    """True when another attempt is at least as good on all three objectives."""
    for other in others:
        if other is candidate:
            continue
        at_least_as_good = (
            other.cv_mean >= candidate.cv_mean
            and other.interp_norm >= candidate.interp_norm
            and other.latency_ms_per_1k <= candidate.latency_ms_per_1k
        )
        strictly_better = (
            other.cv_mean > candidate.cv_mean
            or other.interp_norm > candidate.interp_norm
            or other.latency_ms_per_1k < candidate.latency_ms_per_1k
        )
        if at_least_as_good and strictly_better:
            return True
    return False


def pareto_front(
    attempts: Sequence[AttemptSummary],
) -> list[dict[str, Any]]:
    """The non-dominated feasible attempts, deterministically ordered."""
    feasible_attempts = [attempt for attempt in attempts if attempt.feasible]
    front = [
        attempt
        for attempt in feasible_attempts
        if not is_dominated(attempt, feasible_attempts)
    ]
    front.sort(
        key=lambda attempt: (
            -attempt.cv_mean,
            attempt.latency_ms_per_1k,
            attempt.signature,
        )
    )
    return [
        {
            "signature": attempt.signature,
            "iteration": attempt.iteration,
            "cv_mean": attempt.cv_mean,
            "interp_norm": attempt.interp_norm,
            "latency_ms_per_1k": attempt.latency_ms_per_1k,
            "composite_score": attempt.composite_score,
        }
        for attempt in front
    ]
