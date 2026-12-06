"""JSON views of run state for the web application.

The API never returns the checkpoint verbatim: this module turns `NPState` into
the small, stable shapes the console renders — the run header, execution
progress, the agent activity feed, measured metrics and the iteration history.
Every value is measured by the run; nothing here invents a metric.

The activity feed is derived from what the graph recorded: dataset notes, agent
decisions, rejected plans, per-iteration measurements, fallbacks and the final
decision. It is therefore live while a run is executing and complete after it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from .. import config

__all__ = ["build_activity", "duration_seconds", "progress_of", "status_payload"]

_METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "f1_weighted": "F1 (weighted)",
    "f1_macro": "F1 (macro)",
    "roc_auc": "ROC AUC",
    "r2": "R²",
    "rmse": "RMSE",
    "mae": "MAE",
}

_DECISION_LABELS = {
    "accept": "accepted",
    "refine": "refining",
    "replan": "replanning",
    "stop": "stopped",
}


# --- Public views ----------------------------------------------------------------


def status_payload(
    state: dict[str, Any],
    *,
    created_at: str | None = None,
    finished_at: str | None = None,
    record_status: str | None = None,
    record_error: str | None = None,
) -> dict[str, Any]:
    """Everything the run screen polls for, in one payload."""
    status = str(state.get("status") or "running")
    error = state.get("error")
    if status == "running" and record_status == "failed":
        status = "failed"
        error = error or record_error or "the run stopped unexpectedly"

    requirement = _dump(state.get("requirement")) or {}
    report = state.get("final_report") or {}
    metrics = _metrics(state, report)
    constraints = _constraints(state, report)
    iterations = [_dump(log) for log in state.get("iteration_logs") or []]
    data_summary = dict(state.get("data_summary") or {})
    model_path = state.get("model_path") or report.get("model_path")
    duration = duration_seconds(created_at, finished_at)

    return {
        "run": {
            "id": str(state.get("run_id") or ""),
            "status": status,
            "dataset_name": state.get("dataset_name") or report.get("dataset_name") or "",
            "goal": state.get("user_goal") or "",
            "iteration": int(state.get("iteration") or 0),
            "max_iterations": int(state.get("max_iterations") or config.MAX_ITERATIONS),
            "budget_s": _number(state.get("budget_s")),
            "elapsed_s": duration
            if duration is not None
            else _elapsed_since(created_at),
            "created_at": created_at,
            "finished_at": finished_at,
            "model_family": metrics.get("model_family"),
            "composite_score": metrics.get("composite_score"),
            "primary_metric": metrics.get("primary_metric"),
            "error": error,
            "failed_node": state.get("failed_node"),
            "cancelled": bool(state.get("cancelled")),
            "stop_requested": state.get("stop_requested"),
            "seed": state.get("seed"),
            "clarification_rounds": int(state.get("clarification_rounds") or 0),
        },
        "progress": progress_of(state),
        "requirement": {
            "target_column": requirement.get("target_column"),
            "problem_type": requirement.get("problem_type"),
            "target_confidence": requirement.get("target_confidence"),
            "constraint_weights": requirement.get("constraint_weights"),
            "primary_metric": requirement.get("primary_metric"),
            "assumptions": requirement.get("assumptions") or [],
            "constraints": requirement.get("constraints") or [],
        },
        "clarification": _clarification(state, status),
        "data": {
            "n_rows": data_summary.get("n_rows"),
            "n_cols": data_summary.get("n_cols"),
            "missing_pct": data_summary.get("missing_pct"),
            "categorical_ratio": data_summary.get("categorical_ratio"),
            "target_column": data_summary.get("target_column"),
            "quality_warnings": data_summary.get("quality_warnings") or [],
            "load": _dump(state.get("load_report")) or {},
        },
        "metrics": metrics,
        "constraints": constraints,
        "violations": [item for item in constraints if not item.get("passed")],
        "assumptions": _assumptions(state, report),
        "fallbacks": _fallbacks(state, report),
        "activity": build_activity(state),
        "iterations": iterations,
        "shap": _shap(state, report),
        "decision": _dump(state.get("decision")),
        "report_available": bool(report),
        "model_available": bool(
            model_path and str(model_path).endswith(".joblib") and _exists(model_path)
        ),
    }


def progress_of(state: dict[str, Any]) -> dict[str, Any]:
    """The execution phase and a coarse, monotone progress percentage."""
    status = str(state.get("status") or "running")
    max_iterations = max(1, int(state.get("max_iterations") or 1))
    iteration = int(state.get("iteration") or 0)
    attempts = state.get("attempts") or []

    if status == "finalized":
        percent, phase = 100, "Complete"
    elif status == "awaiting_clarification":
        percent, phase = 12, "Waiting for your answer"
    elif state.get("requirement") is None:
        percent, phase = 6, "Understanding the objective"
    elif not attempts:
        percent, phase = 18, "Profiling the data and planning the first pipeline"
    else:
        percent = int(min(92, 25 + (iteration / max_iterations) * 65))
        last = _last_agent_decision(state)
        if last == "planning":
            phase = "Executing the planned pipeline"
        elif last == "reflection":
            phase = "Reflecting on the weakest block"
        elif last == "decision":
            phase = "Deciding the next step"
        else:
            phase = "Measuring candidate pipelines"
        if status == "failed":
            phase = "Stopped before completion"

    return {
        "percent": percent,
        "phase": phase,
        "iteration": iteration,
        "max_iterations": max_iterations,
    }


def build_activity(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent activity feed, newest state at the end, in run order."""
    items: list[dict[str, Any]] = []
    data_summary = dict(state.get("data_summary") or {})
    if data_summary:
        missing = _number(data_summary.get("missing_pct")) or 0.0
        items.append(
            {
                "kind": "system",
                "title": "Dataset profiled",
                "detail": (
                    f"{_integer(data_summary.get('n_rows'))} rows × "
                    f"{_integer(data_summary.get('n_cols'))} columns · "
                    f"{missing:.1f}% missing"
                ),
                "iteration": 0,
            }
        )
    for note in state.get("data_notes") or []:
        items.append(
            {"kind": "warning", "title": "Data note", "detail": str(note), "iteration": 0}
        )

    failures_by_iteration: dict[int, list[dict]] = {}
    for failure in state.get("verification_failures") or []:
        failures_by_iteration.setdefault(int(failure.get("iteration") or 0), []).append(failure)
    errors_by_iteration: dict[int, list[dict]] = {}
    for failure in state.get("execution_errors") or []:
        errors_by_iteration.setdefault(int(failure.get("iteration") or 0), []).append(failure)

    logs = {int(log.iteration): log for log in state.get("iteration_logs") or []}
    measured: set[int] = set()

    def emit_measurement(iteration: int) -> None:
        if iteration in measured:
            return
        measured.add(iteration)
        for failure in failures_by_iteration.get(iteration, []):
            items.append(
                {
                    "kind": "warning",
                    "title": "Plan rejected",
                    "detail": _failure_text(failure),
                    "iteration": iteration,
                }
            )
        for failure in errors_by_iteration.get(iteration, []):
            items.append(
                {
                    "kind": "error",
                    "title": "Stage error",
                    "detail": _error_text(failure),
                    "iteration": iteration,
                }
            )
        log = logs.get(iteration)
        if log is None:
            return
        for fallback in _field(log, "fallbacks") or []:
            items.append(
                {
                    "kind": "warning",
                    "title": "Fallback applied",
                    "detail": _fallback_text(fallback),
                    "iteration": iteration,
                }
            )
        plan = _field(log, "plan_summary") or {}
        metric = _field(log, "primary_metric") or "primary metric"
        cv_mean = _number(_field(log, "cv_mean"))
        composite = _number(_field(log, "composite_score"))
        decision = str(_field(log, "decision") or "")
        items.append(
            {
                "kind": "measure" if decision not in ("accept", "stop") else "success",
                "title": f"Iteration {iteration} measured",
                "detail": (
                    f"{_metric_label(metric)} {cv_mean:.3f} · "
                    f"composite {composite:.3f} · "
                    f"{plan.get('model_family') or 'pipeline'}"
                ),
                "iteration": iteration,
            }
        )

    for decision in state.get("agent_decisions") or []:
        agent = str(decision.get("agent") or "")
        iteration = int(decision.get("iteration") or 0)
        detail = str(decision.get("detail") or "")
        if agent == "requirement":
            items.append(
                {
                    "kind": "agent",
                    "title": "Requirement understood",
                    "detail": detail,
                    "iteration": 0,
                }
            )
            if state.get("clarification_answer") and state.get("clarification_resolved"):
                items.append(
                    {
                        "kind": "agent",
                        "title": "Clarification answered",
                        "detail": f"You answered: {state.get('clarification_answer')}",
                        "iteration": 0,
                    }
                )
            elif state.get("clarification_question") and not state.get(
                "clarification_resolved"
            ):
                items.append(
                    {
                        "kind": "waiting",
                        "title": "Clarification requested",
                        "detail": str(state.get("clarification_question")),
                        "iteration": 0,
                    }
                )
            continue
        if agent not in ("planning", "reflection", "decision"):
            continue
        if agent in ("reflection", "decision"):
            emit_measurement(iteration)
        if agent == "decision":
            outcome = str(decision.get("outcome") or "")
            title = f"Decision: {_DECISION_LABELS.get(outcome, outcome or 'stop')}"
            if decision.get("forced"):
                title += " (forced)"
        elif agent == "reflection":
            title = "Weakest block reflected"
        else:
            title = "Pipeline planned"
        items.append(
            {"kind": "agent", "title": title, "detail": detail, "iteration": iteration}
        )

    for iteration in sorted(logs):
        emit_measurement(iteration)

    report = state.get("final_report") or {}
    status = str(state.get("status") or "")
    if status == "finalized" and report:
        items.append(
            {
                "kind": "final",
                "title": "Run finalized",
                "detail": (
                    f"{report.get('model_family')} · "
                    f"composite {_number(report.get('composite_score')):.3f} · "
                    f"{_DECISION_LABELS.get(str(report.get('final_decision')), 'stopped')}"
                ),
                "iteration": int(report.get("best_iteration") or 0),
            }
        )
    elif status == "failed":
        items.append(
            {
                "kind": "error",
                "title": "Run stopped",
                "detail": str(state.get("error") or "the run did not complete"),
                "iteration": 0,
            }
        )
    return items


def duration_seconds(
    created_at: str | None, finished_at: str | None
) -> float | None:
    """Wall-clock seconds between two ISO timestamps, or None."""
    start = _datetime(created_at)
    end = _datetime(finished_at)
    if start is None or end is None:
        return None
    return max(0.0, (end - start).total_seconds())


# --- Metrics --------------------------------------------------------------------


def _metrics(state: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    best = state.get("best")
    summary = _field(best, "summary") or state.get("last_summary")
    attempt = _field(best, "attempt") or state.get("last_attempt_result")
    validation = _field(best, "validation") or state.get("last_validation")

    holdout = (
        report.get("holdout_metrics")
        or _field(validation, "raw_metrics")
        or state.get("last_holdout_metrics")
        or {}
    )
    cv = report.get("cv_metrics") or {}
    if not cv:
        cv = {
            name: {
                "mean": _field(item, "mean"),
                "std": _field(item, "std"),
            }
            for name, item in (_field(attempt, "cv") or {}).items()
        }

    composite = report.get("composite_score")
    if composite is None:
        composite = _field(validation, "composite_score")
    latency = report.get("latency_ms_per_1k")
    if latency is None:
        latency = _field(summary, "latency_ms_per_1k")
    model_family = report.get("model_family") or _field(
        _field(best, "plan"), "model_family"
    )

    components = None
    if validation is not None:
        components = {
            "accuracy": _field(validation, "accuracy_norm"),
            "latency": _field(validation, "latency_norm"),
            "interpretability": _field(validation, "interp_norm"),
        }

    return {
        "primary_metric": report.get("primary_metric")
        or _field(summary, "primary_metric"),
        "holdout": _dump(holdout),
        "cv": _dump(cv),
        "composite_score": composite,
        "latency_ms_per_1k": latency,
        "score_components": components,
        "feasible": _field(validation, "feasible"),
        "best_iteration": _field(best, "iteration"),
        "model_family": model_family,
        "attempt_count": len(state.get("attempts") or []),
    }


def _constraints(state: dict[str, Any], report: dict[str, Any]) -> list[dict[str, Any]]:
    table = report.get("constraint_table")
    if table:
        return [_dump(item) for item in table]
    best = state.get("best")
    validation = _field(best, "validation") or state.get("last_validation")
    return [_dump(item) for item in (_field(validation, "constraint_results") or [])]


def _assumptions(state: dict[str, Any], report: dict[str, Any]) -> list[str]:
    values = list(report.get("assumptions") or [])
    if not values:
        requirement = _dump(state.get("requirement")) or {}
        values = [*requirement.get("assumptions", []), *(state.get("data_notes") or [])]
    return _unique(values)


def _fallbacks(state: dict[str, Any], report: dict[str, Any]) -> list[dict[str, Any]]:
    values = list(report.get("fallbacks") or [])
    if not values:
        seen: set[str] = set()
        for log in state.get("iteration_logs") or []:
            for record in _field(log, "fallbacks") or []:
                key = repr(sorted((str(k), str(v)) for k, v in dict(record).items()))
                if key in seen:
                    continue
                seen.add(key)
                values.append(dict(record))
    values.extend(_dump(item) for item in report.get("unsupported_recommendations") or [])
    return values


def _shap(state: dict[str, Any], report: dict[str, Any]) -> dict[str, Any] | None:
    summary = report.get("shap_summary")
    if summary:
        return _dump(summary)
    execution = state.get("last_execution")
    summary = _field(execution, "shap_summary")
    return _dump(summary) if summary else None


def _clarification(state: dict[str, Any], status: str) -> dict[str, Any] | None:
    question = state.get("clarification_question")
    if status != "awaiting_clarification" or not question:
        return None
    columns = [
        str(item["name"])
        for item in (state.get("meta_features") or {}).get("columns") or []
        if isinstance(item, dict) and item.get("name")
    ]
    return {
        "question": str(question),
        "round": int(state.get("clarification_rounds") or 0) + 1,
        "max_rounds": int(config.MAX_CLARIFICATION_ROUNDS),
        "columns": columns[:120],
    }


# --- Helpers --------------------------------------------------------------------


def _last_agent_decision(state: dict[str, Any]) -> str | None:
    decisions = state.get("agent_decisions") or []
    if not decisions:
        return None
    return str(decisions[-1].get("agent") or "")


def _failure_text(record: dict[str, Any]) -> str:
    if record.get("detail"):
        return str(record["detail"])
    failures = record.get("failures")
    if failures:
        return "; ".join(str(item) for item in failures)
    return str(record.get("kind") or "the plan did not verify")


def _error_text(record: dict[str, Any]) -> str:
    return str(record.get("error") or "a stage failed")


def _fallback_text(record: dict[str, Any]) -> str:
    requested = record.get("requested")
    selected = record.get("selected") or record.get("used") or record.get("alternative_used")
    reason = record.get("reason")
    if requested and selected:
        return f"{requested} → {selected}" + (f" ({reason})" if reason else "")
    if record.get("detail"):
        return str(record["detail"])
    return str(reason or "a component was adjusted")


def _metric_label(name: str) -> str:
    return _METRIC_LABELS.get(str(name), str(name).replace("_", " ").title() or "Metric")


def _dump(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    return value


def _field(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _integer(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def _exists(path: Any) -> bool:
    from pathlib import Path

    try:
        return Path(str(path)).is_file()
    except OSError:
        return False


def _datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _elapsed_since(value: str | None) -> float | None:
    start = _datetime(value)
    if start is None:
        return None
    return max(0.0, (datetime.now(UTC) - start).total_seconds())


def _unique(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            kept.append(text)
    return kept
