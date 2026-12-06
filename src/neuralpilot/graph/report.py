"""Assemble the persisted `FinalReport` from a finished run's state.

The report is built from measured values only: the best attempt's validation
report, its measured CV/holdout metrics, its resources, the constraint table and
the recorded iteration history. It never re-runs anything and never asks an
LLM, so finalizing a resumed run produces the same report the run would have
produced had it never paused.

`FinalReport` is the Pydantic contract in `schemas.py`, so what is persisted is
validated before it is written to the experiment store or the report file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import provenance
from ..schemas import (
    BestAttempt,
    FinalReport,
    ReproducibilityBlock,
    RequirementSpec,
    RunHistoryEntry,
    TuningBlock,
)
from ..validation.constraints import closest_per_violation

__all__ = ["build_final_report"]


def build_final_report(state: Mapping[str, Any], *, model_path: str) -> FinalReport:
    """The final report of ``state``'s best completed attempt."""
    best = state.get("best")
    requirement = state.get("requirement")
    if best is None or not isinstance(best, BestAttempt):
        raise ValueError("a final report needs a completed best attempt")
    if not isinstance(requirement, RequirementSpec):  # pragma: no cover - guarded upstream
        raise ValueError("a final report needs the run's requirement specification")

    validation = best.validation
    attempt = best.attempt
    logs = list(state.get("iteration_logs") or [])
    attempts = list(state.get("attempts") or [])
    decision = state.get("decision")
    final_decision = decision.decision if decision is not None else "stop"
    rationale = decision.rationale if decision is not None else "the run ended without a decision"
    forced = bool(decision.forced) if decision is not None else False
    closest_entries = [
        (f"iteration {item.iteration}", item.constraint_results)
        for item in attempts
        if item.constraint_results
    ]

    return FinalReport(
        run_id=str(state.get("run_id") or ""),
        dataset_name=str(state.get("dataset_name") or ""),
        target_column=requirement.target_column,
        problem_type=requirement.problem_type,
        model_family=best.plan.model_family,
        model_path=str(model_path),
        primary_metric=attempt.primary_metric,
        metrics=dict(validation.raw_metrics),
        holdout_metrics=dict(validation.raw_metrics),
        cv_metrics={
            name: {"mean": float(summary.mean), "std": float(summary.std)}
            for name, summary in attempt.cv.items()
        },
        composite_score=float(validation.composite_score),
        best_iteration=int(best.iteration),
        best_signature=best.summary.signature,
        best_hyperparameters=dict(attempt.best_params),
        latency_ms_per_1k=float(best.summary.latency_ms_per_1k),
        resources={
            "train_seconds": float(attempt.resources.train_s),
            "hpo_seconds": float(attempt.resources.hpo_s),
            "latency_ms_per_1k": float(attempt.resources.latency_ms_per_1k),
            "model_bytes": attempt.resources.model_bytes,
            "peak_rss_mb": attempt.resources.peak_rss_mb,
        },
        tuning=TuningBlock(
            tuner=best.plan.tuning.component,
            requested_trials=int(best.plan.tuning.n_trials),
            completed_trials=int(attempt.n_trials_completed),
            stopped_reason=attempt.hpo_stopped_reason,
        ),
        constraint_weights=requirement.constraint_weights,
        acceptable=bool(
            validation.feasible and final_decision in ("accept", "stop")
        ),
        feasible=bool(validation.feasible),
        constraint_table=list(validation.constraint_results),
        feasible_count=sum(1 for item in attempts if item.feasible),
        attempt_count=len(attempts),
        pareto_front=_pareto_front(attempts),
        closest_per_violation=closest_per_violation(closest_entries),
        best_plan=best.plan,
        unsupported_recommendations=list(state.get("unsupported_recommendations") or []),
        verification_failures=list(state.get("verification_failures") or []),
        execution_errors=list(state.get("execution_errors") or []),
        agent_decisions=list(state.get("agent_decisions") or []),
        fallbacks=_iteration_fallbacks(logs),
        mlflow_run_id=state.get("mlflow_run_id"),
        shap_summary=(
            state.get("last_execution").shap_summary
            if state.get("last_execution") is not None
            else None
        ),
        assumptions=_unique(
            [
                *requirement.assumptions,
                *[str(note) for note in state.get("data_notes") or []],
            ]
        ),
        data=dict(state.get("data_summary") or {}),
        final_decision=final_decision,
        final_decision_rationale=rationale,
        final_decision_forced=forced,
        run_history=[RunHistoryEntry.from_log(log) for log in logs],
        reproducibility=ReproducibilityBlock(
            seed=state.get("seed"),
            max_iterations=state.get("max_iterations"),
            budget_s=state.get("budget_s"),
            code_version=provenance.code_version(),
            lib_versions=provenance.lib_versions(),
            dataset_fingerprint=state.get("dataset_fingerprint"),
        ),
    )


def _iteration_fallbacks(logs: list[Any]) -> list[dict]:
    """Every fallback the run recorded, in iteration order, kept once."""
    seen: set[str] = set()
    fallbacks: list[dict] = []
    for log in logs:
        for record in log.fallbacks:
            key = repr(sorted((str(k), str(v)) for k, v in record.items()))
            if key in seen:
                continue
            seen.add(key)
            fallbacks.append(record)
    return fallbacks


def _pareto_front(attempts: list[Any]) -> list[dict[str, Any]]:
    from ..validation.report import pareto_front

    return pareto_front(attempts)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique

