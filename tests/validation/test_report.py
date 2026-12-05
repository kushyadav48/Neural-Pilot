"""Validation report: scoring, feasibility and the deterministic Pareto front."""

from __future__ import annotations

import pytest

from neuralpilot import config
from neuralpilot.schemas import (
    AttemptResult,
    AttemptSummary,
    Constraint,
    MetricSummary,
    ResourceUsage,
    SplitSpec,
)
from neuralpilot.validation import report as report_module


def _attempt(**overrides) -> AttemptResult:
    values = {
        "model_family": "LinearModel",
        "primary_metric": "f1_weighted",
        "cv": {
            "f1_weighted": MetricSummary(
                mean=0.82, std=0.01, folds=[0.81, 0.82, 0.83]
            )
        },
        "split": SplitSpec(strategy="stratified"),
        "resources": ResourceUsage(
            train_s=10.0, hpo_s=2.0, latency_ms_per_1k=25.0
        ),
    }
    values.update(overrides)
    return AttemptResult(**values)


def test_report_scores_the_attempt_and_checks_its_constraints():
    report = report_module.build_report(
        attempt=_attempt(),
        metrics={"f1_weighted": 0.82},
        model_family="LinearModel",
        constraints=[Constraint(name="min_primary_metric", threshold=0.8)],
    )

    reference = config.LATENCY_REFERENCE_MS_PER_1K
    assert report.feasible
    assert report.constraint_results[0].passed
    assert report.accuracy_norm == pytest.approx(0.82)
    assert report.interp_norm == pytest.approx(1.0)
    assert report.composite_score == pytest.approx(
        0.7 * 0.82 + 0.15 * (1.0 - 25.0 / reference) + 0.15 * 1.0
    )
    assert report.raw_metrics == {"f1_weighted": 0.82}
    assert report.latency_ms_per_1k == pytest.approx(25.0)


def test_a_failed_hard_constraint_makes_the_report_infeasible():
    report = report_module.build_report(
        attempt=_attempt(),
        metrics={"f1_weighted": 0.82},
        model_family="LinearModel",
        constraints=[
            Constraint(name="min_primary_metric", threshold=0.9),
            Constraint(name="max_latency_ms_per_1k", threshold=10.0, kind="soft"),
        ],
    )

    assert not report.feasible
    assert [result.passed for result in report.constraint_results] == [False, False]


def test_a_report_without_constraints_is_feasible():
    report = report_module.build_report(
        attempt=_attempt(), metrics={}, model_family="LinearModel"
    )

    assert report.feasible
    assert report.constraint_results == []


def test_pareto_front_excludes_dominated_and_infeasible_attempts():
    def summary(
        signature: str, cv_mean: float, latency: float, interp: float, feasible: bool = True
    ) -> AttemptSummary:
        return AttemptSummary(
            signature=signature,
            iteration=1,
            model_family="LinearModel",
            preprocessing=[],
            feature_engineering=[],
            tuning="NoTuning",
            primary_metric="f1_weighted",
            cv_mean=cv_mean,
            cv_std=0.01,
            composite_score=cv_mean,
            latency_ms_per_1k=latency,
            interp_norm=interp,
            feasible=feasible,
        )

    attempts = [
        summary("best", 0.8, 10.0, 0.6),
        summary("dominated", 0.7, 12.0, 0.5),
        summary("fast", 0.75, 5.0, 0.4),
        summary("infeasible", 0.95, 1.0, 1.0, feasible=False),
    ]
    front = report_module.pareto_front(attempts)

    assert [entry["signature"] for entry in front] == ["best", "fast"]
    assert report_module.pareto_front(attempts) == front


def test_dominance_is_strict_on_at_least_one_objective():
    equal_a = AttemptSummary(
        signature="a", iteration=1, model_family="LinearModel", preprocessing=[],
        feature_engineering=[], tuning="NoTuning", primary_metric="f1_weighted",
        cv_mean=0.8, cv_std=0.0, composite_score=0.8, latency_ms_per_1k=10.0,
        interp_norm=0.6,
    )
    equal_b = equal_a.model_copy(update={"signature": "b"})

    assert not report_module.is_dominated(equal_a, [equal_a, equal_b])
