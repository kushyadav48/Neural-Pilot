"""One function per workflow step, wrapped by `graph.build` into graph nodes.

Every node is a pure-ish transition over `NPState`: it reads the checkpointed
state, may call one agent or the deterministic engine, and returns only the
fields it changed. Appended lists (attempts, scores, agent decisions, recorded
failures) use reducers, so history survives a resume.

The nodes are written as `(state, context)` functions rather than methods so
tests can call one in isolation, and `graph.build` binds a `RunContext` to each
of them.

Nothing here writes or executes code: the only way a plan runs is
`context.executor`, which defaults to `engine.runner.run_plan` and receives the
verified, registry-resolved plan.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, cast

from langgraph.types import interrupt

from .. import config
from ..agents.decision_agent import decide as decide_agent
from ..agents.planning_agent import generate_plan
from ..agents.reflection_agent import reflect as reflect_agent
from ..agents.requirement_agent import understand_requirement
from ..engine.dataset_metadata import build_dataset_metadata
from ..engine.runner import ExecutionConfig
from ..errors import DatasetLoadError, ExecutionError, InvalidTargetError
from ..memory.store import ExperimentRecord
from ..meta_features import extract_meta_features
from ..repository import retrieve_similar_experiments
from ..schemas import (
    AttemptSummary,
    BestAttempt,
    IterationLog,
    RequirementSpec,
    SplitSpec,
)
from ..validation.report import build_report
from ..verification import verify_plan as check_plan
from . import plans as plan_helpers
from .context import RunContext
from .decision import guard_decision
from .plans import categorical_cardinality, deterministic_plan, plan_signature, plan_summary
from .report import build_final_report
from .state import NPState, StopReason, plan_reset

__all__ = [
    "CLARIFY_CANCEL",
    "apply_clarification",
    "clarify",
    "decide",
    "evaluate",
    "execute",
    "extract_metadata",
    "fail",
    "finalize",
    "persist",
    "plan",
    "prepare",
    "receive_inputs",
    "record",
    "reflect",
    "retrieve_knowledge",
    "score",
    "start_iteration",
    "understand",
    "verify_plan",
]

logger = logging.getLogger(__name__)

# Resuming a paused run with this answer means "the user cancelled".
CLARIFY_CANCEL = "__neuralpilot_cancel__"
_QUESTION_COLUMNS = 8


# --- Setup ------------------------------------------------------------------------


def receive_inputs(state: NPState, ctx: RunContext) -> dict:
    """Step 1: accept the uploaded dataset path and the user's objective."""
    path = Path(str(state.get("dataset_path") or ""))
    if not path.is_file():
        raise DatasetLoadError(
            "the uploaded dataset could not be found", details={"path": str(path)}
        )
    stop = _stop(state, ctx, "cancelled")
    if stop is not None:
        return stop
    return {
        "dataset_path": str(path.resolve()),
        "dataset_name": state.get("dataset_name") or path.name,
        "status": "running",
    }


def extract_metadata(state: NPState, ctx: RunContext) -> dict:
    """Step 2: parse the dataset and extract its agent-facing metadata."""
    loaded = ctx.resources.dataset(
        state["dataset_path"], fingerprint=state.get("dataset_fingerprint")
    )
    metadata = build_dataset_metadata(loaded, objective=state.get("user_goal") or "")
    meta = extract_meta_features(loaded.frame).to_dict()
    quality = metadata.quality.model_dump(mode="json")
    drops = _leakage_drops(quality)
    return {
        "dataset_fingerprint": loaded.fingerprint,
        "dataset_name": loaded.name,
        "load_report": {
            "encoding": loaded.encoding,
            "delimiter": loaded.delimiter,
            "n_rows": loaded.n_rows,
            "n_cols": loaded.n_cols,
            "warnings": list(loaded.warnings),
            "assumptions": list(loaded.assumptions),
        },
        "data_summary": {
            "n_rows": loaded.n_rows,
            "n_cols": loaded.n_cols,
            "missing_pct": float(meta.get("missing_pct") or 0.0),
            "categorical_ratio": float(meta.get("categorical_ratio") or 0.0),
            "duplicate_rows": int(quality.get("n_duplicate_rows") or 0),
            "quality_warnings": list(metadata.warnings),
        },
        "data_notes": _unique([*loaded.assumptions, *loaded.warnings, *metadata.warnings]),
        "data_quality": quality,
        "meta_features": meta,
        "drop_columns": drops,
        "status": "running",
    }


# --- Requirement understanding and clarification -----------------------------------


def understand(state: NPState, ctx: RunContext) -> dict:
    """Step 3: the Requirement Understanding Agent names the target and task."""
    stop = _stop(state, ctx, "cancelled")
    if stop is not None:
        return stop
    assessment = understand_requirement(
        state.get("user_goal") or "",
        state.get("meta_features") or {},
        llm=ctx.llm,
        metadata={"run_id": state.get("run_id")},
    )
    spec = assessment.spec
    updates: dict[str, Any] = {
        "requirement": spec,
        "agent_decisions": [
            {
                "agent": "requirement",
                "iteration": 0,
                "outcome": "understood",
                "detail": (
                    f"target={spec.target_column} task={spec.problem_type} "
                    f"confidence={spec.target_confidence:.2f}"
                ),
            }
        ],
    }
    question = assessment.clarifying_question
    if question and spec.target_confidence < config.TARGET_CONFIDENCE_THRESHOLD:
        updates.update(
            {
                "clarification_question": question,
                "clarification_resolved": False,
                "status": "awaiting_clarification",
            }
        )
    else:
        updates.update(
            {
                "clarification_question": None,
                "clarification_resolved": True,
                "status": "running",
            }
        )
    return updates


def clarify(state: NPState, ctx: RunContext) -> dict:
    """Steps 4-5: pause for the one clarification the run may ask.

    `interrupt` stores the question in the checkpoint and stops the graph. The
    run resumes with `apply_clarification`, which calls the compiled graph with
    ``Command(resume=answer)``; the node re-runs and `interrupt` returns that
    answer. A cancelled answer resumes the run in its cancelled state instead.
    """
    question = state.get("clarification_question") or "Which column should be predicted?"
    payload = {
        "run_id": state.get("run_id"),
        "question": question,
        "round": int(state.get("clarification_rounds") or 0) + 1,
        "max_rounds": config.MAX_CLARIFICATION_ROUNDS,
        "columns": _column_names(state),
    }
    answer = interrupt(payload)
    if isinstance(answer, dict) and answer.get("cancel"):
        return _stop(state, ctx, "cancelled") or {"cancelled": True}
    if str(answer).strip() == CLARIFY_CANCEL:
        return _stop(state, ctx, "cancelled") or {"cancelled": True}
    return apply_clarification(state, str(answer))


def apply_clarification(state: NPState, answer: str) -> dict:
    """Turn the user's answer into a checked requirement, or re-ask.

    Pure function of the state and the answer: it is used by the `clarify` node
    and can be tested without a graph. An answer that names no dataset column
    re-asks while ``MAX_CLARIFICATION_ROUNDS`` allows it and then fails with an
    actionable message, so a run never plans against a guessed target.
    """
    requirement = state.get("requirement")
    if requirement is None:  # pragma: no cover - only reachable after a corrupt checkpoint
        raise ExecutionError("a clarification arrived before the requirement was understood")
    names = _column_names(state)
    column = _match_column(answer, names)
    rounds = int(state.get("clarification_rounds") or 0) + 1

    if column is None:
        message = (
            f"the answer '{_trim(answer)}' does not name a column in the dataset"
        )
        if rounds >= config.MAX_CLARIFICATION_ROUNDS:
            return {
                "clarification_rounds": rounds,
                "clarification_answer": answer,
                "clarification_failed": message,
                "clarification_question": state.get("clarification_question"),
                "status": "failed",
                "error": message,
                "failed_node": "clarify",
                "execution_errors": [
                    {
                        "node": "clarify",
                        "iteration": 0,
                        "kind": "clarification",
                        "error": message,
                    }
                ],
            }
        return {
            "clarification_rounds": rounds,
            "clarification_answer": answer,
            "clarification_question": _ask_again(names),
            "clarification_resolved": False,
            "status": "awaiting_clarification",
        }

    updated = _requirement_with_target(requirement, column, state.get("meta_features") or {})
    return {
        "clarification_rounds": rounds,
        "clarification_answer": answer,
        "clarification_question": None,
        "clarification_resolved": True,
        "requirement": updated,
        "status": "running",
        "agent_decisions": [
            {
                "agent": "requirement",
                "iteration": 0,
                "outcome": "clarified",
                "detail": f"the user confirmed target={column}",
            }
        ],
    }


# --- Preparation and knowledge ------------------------------------------------------


def prepare(state: NPState, ctx: RunContext) -> dict:
    """Deterministic data preparation between clarification and planning."""
    stop = _stop(state, ctx, "cancelled")
    if stop is not None:
        return stop
    requirement = _requirement(state)
    loaded = ctx.resources.dataset(
        state["dataset_path"], fingerprint=state.get("dataset_fingerprint")
    )
    if requirement.target_column not in loaded.frame.columns:
        raise InvalidTargetError(
            f"target column '{requirement.target_column}' is not in the dataset",
            details={"run_id": state.get("run_id")},
        )
    meta = extract_meta_features(
        loaded.frame, target_column=requirement.target_column
    ).to_dict()
    n_unique = categorical_cardinality(loaded.frame, requirement.target_column)
    split = SplitSpec(
        strategy=cast(Any, _split_strategy(requirement)),
        test_size=config.HOLDOUT_FRACTION,
        n_folds=config.CV_FOLDS,
        seed=int(state.get("seed") or config.SEED),
        group_column=requirement.group_column,
        time_column=requirement.time_column,
        hpo_max_rows=config.HPO_MAX_ROWS,
    )
    summary = dict(state.get("data_summary") or {})
    summary.update(
        {
            "n_rows": loaded.n_rows,
            "n_cols": loaded.n_cols,
            "missing_pct": float(meta.get("missing_pct") or 0.0),
            "categorical_ratio": float(meta.get("categorical_ratio") or 0.0),
            "target_column": requirement.target_column,
            "problem_type": requirement.problem_type,
        }
    )
    return {
        "meta_features": meta,
        "categorical_cardinality": n_unique,
        "split_spec": split,
        "data_summary": summary,
        "budget_started_at": time.time(),
        "status": "running",
    }


def retrieve_knowledge(state: NPState, ctx: RunContext) -> dict:
    """Retrieve similar past experiments for the planner; failures are recorded."""
    try:
        similar = retrieve_similar_experiments(
            state.get("meta_features") or {},
            path=ctx.store.path,
            exclude_run_id=state.get("run_id"),
        )
    except Exception as exc:  # noqa: BLE001 - retrieval must never fail a run
        message = f"{type(exc).__name__}: {exc}"
        logger.warning("experiment retrieval failed: %s", message)
        return {
            "similar_experiments": [],
            "knowledge_passages": [],
            "iteration_fallbacks": [
                {
                    "category": "retrieval",
                    "requested": "similar experiments",
                    "selected": "none",
                    "reason": message,
                }
            ],
        }

    enriched: list[dict] = []
    for item in similar:
        record = None
        try:
            record = ctx.store.get(item["run_id"])
        except Exception:  # noqa: BLE001 - one unreadable row must not stop retrieval
            record = None
        entry = dict(item)
        if record is not None:
            entry.update(
                {
                    "plan": record.plan,
                    "composite_score": record.composite_score,
                    "model_family": record.model_family,
                }
            )
        enriched.append(entry)
    return {"similar_experiments": enriched, "knowledge_passages": []}


# --- Iteration control ---------------------------------------------------------------


def start_iteration(state: NPState, ctx: RunContext) -> dict:
    """Advance the iteration counter and apply the run's hard limits."""
    stop = _stop(state, ctx, "cancelled")
    if stop is not None:
        return stop
    iteration = int(state.get("iteration") or 0) + 1
    updates = plan_reset()
    updates.update(
        {
            "iteration": iteration,
            "previous_plan": state.get("plan"),
            "status": "running",
        }
    )
    advanced = cast(NPState, {**state, "iteration": iteration})
    cap = _stop(advanced, ctx, "iteration_cap")
    if cap is not None:
        updates.update(cap)
        return updates
    budget = _stop(advanced, ctx, "budget")
    if budget is not None:
        updates.update(budget)
    return updates


def plan(state: NPState, ctx: RunContext) -> dict:
    """Step 6: the Planning Agent designs the next pipeline.

    A refinement (a decision of ``refine`` with a checked reflection) passes the
    previous plan and the reflection so only the diagnosed block changes. A
    retry after verification failed passes the failure back to the planner.
    Once `MAX_PLAN_ATTEMPTS` planner plans have been rejected, or the planner
    itself fails, the deterministic fallback plan is used instead.
    """
    stop = _stop(state, ctx, "cancelled")
    if stop is not None:
        return stop
    attempt = int(state.get("plan_attempt") or 0)
    requirement = _requirement(state)
    iteration = int(state.get("iteration") or 1)

    if attempt >= config.MAX_PLAN_ATTEMPTS:
        return _fallback(
            state,
            requirement,
            reason=(
                state.get("verification_failure")
                or f"the planner produced {attempt} plan(s) that did not verify"
            ),
        )

    refine = state.get("last_reflection") is not None and not state.get("replan_requested")
    try:
        output = generate_plan(
            requirement,
            state.get("meta_features") or {},
            goal=state.get("user_goal") or "",
            similar_experiments=state.get("similar_experiments") or [],
            previous_attempts=state.get("attempts") or [],
            unsupported_recommendations=state.get("unsupported_recommendations") or [],
            knowledge_passages=state.get("knowledge_passages") or [],
            previous_plan=state.get("previous_plan") if refine else None,
            reflection=state.get("last_reflection") if refine else None,
            iteration=iteration,
            llm=ctx.llm,
            metadata={"run_id": state.get("run_id"), "attempt": attempt + 1},
            verification_feedback=state.get("verification_failure"),
        )
    except Exception as exc:  # noqa: BLE001 - a planning failure falls back, never aborts
        message = f"{type(exc).__name__}: {exc}"
        logger.warning("planning failed on iteration %d: %s", iteration, message)
        return _fallback(state, requirement, reason=message, error=message)

    return {
        "candidate_plan": output.plan,
        "plan_attempt": attempt + 1,
        "plan_source": "planner",
        "unsupported_recommendations": list(output.unsupported),
        "agent_decisions": [
            {
                "agent": "planning",
                "iteration": iteration,
                "outcome": "planned",
                "detail": (
                    f"attempt {attempt + 1}: {output.plan.model_family} with "
                    f"{output.plan.tuning.component}"
                    + (" (refinement)" if refine else "")
                ),
            }
        ],
    }


def verify_plan(state: NPState, ctx: RunContext) -> dict:
    """Step 7: check the plan against the data and reject repeated plans."""
    candidate = state.get("candidate_plan")
    iteration = int(state.get("iteration") or 1)
    if candidate is None:
        return {
            "verification_failure": "the planner returned no plan",
            "failed_plan": None,
            "plan": None,
            "verification_failures": [
                {
                    "iteration": iteration,
                    "kind": "empty_plan",
                    "detail": "the planner returned no plan",
                }
            ],
        }

    requirement = _requirement(state)
    frame = ctx.resources.frame(
        state["dataset_path"], fingerprint=state.get("dataset_fingerprint")
    )
    cardinality = state.get("categorical_cardinality")
    n_unique = int(
        cardinality if cardinality is not None else categorical_cardinality(
            frame, requirement.target_column
        )
    )
    verification = check_plan(
        candidate,
        frame,
        problem_type=requirement.problem_type,
        target_column=requirement.target_column,
    )
    resolved, fallbacks = plan_helpers.resolved_plan(
        candidate, problem_type=requirement.problem_type, n_unique=n_unique
    )
    signature = plan_signature(resolved)
    seen = set(state.get("seen_signatures") or [])
    seen.update(attempt.signature for attempt in state.get("attempts") or [])

    if signature in seen:
        reason = (
            f"plan signature {signature} was already proposed or measured; "
            "the same pipeline is not executed twice"
        )
        return {
            "plan": None,
            "plan_signature": signature,
            "verification_failure": reason,
            "plan_rejection": reason,
            "failed_plan": resolved,
            "duplicate_rejections": int(state.get("duplicate_rejections") or 0) + 1,
            "seen_signatures": [signature],
            "verification_failures": [
                {
                    "iteration": iteration,
                    "kind": "duplicate",
                    "signature": signature,
                    "detail": reason,
                }
            ],
        }

    if not verification.passed:
        detail = "; ".join(verification.failures)
        return {
            "plan": None,
            "plan_signature": signature,
            "verification_failure": detail,
            "plan_rejection": detail,
            "failed_plan": resolved,
            "seen_signatures": [signature],
            "verification_warnings": list(verification.warnings),
            "verification_failures": [
                {
                    "iteration": iteration,
                    "kind": "verification",
                    "signature": signature,
                    "failures": list(verification.failures),
                }
            ],
        }

    warnings = list(verification.warnings)
    previous = list(state.get("iteration_fallbacks") or [])
    if fallbacks:
        warnings.append(
            f"{len(fallbacks)} component fallback(s) were applied by the registry"
        )
    return {
        "plan": resolved.model_copy(update={"iteration": iteration}),
        "plan_signature": signature,
        "plan_rejection": None,
        "verification_failure": None,
        "verification_warnings": _unique(warnings),
        "seen_signatures": [signature],
        "iteration_fallbacks": _dedupe_records([*previous, *fallbacks]),
        "status": "running",
    }


# --- Execution, evaluation and scoring ------------------------------------------------


def execute(state: NPState, ctx: RunContext) -> dict:
    """Step 9: run the verified plan through the deterministic execution engine."""
    stop = _stop(state, ctx, "cancelled")
    if stop is not None:
        return stop
    plan_spec = state.get("plan")
    requirement = _requirement(state)
    if plan_spec is None:
        raise ExecutionError("execution was requested without a verified plan")
    iteration = int(state.get("iteration") or 1)
    run_id = str(state["run_id"])
    frame = ctx.resources.frame(
        state["dataset_path"], fingerprint=state.get("dataset_fingerprint")
    )
    settings = ExecutionConfig(
        run_id=_attempt_id(run_id, iteration),
        seed=int(state.get("seed") or config.SEED),
        split=state.get("split_spec"),
        explain=ctx.explain,
        save_model=True,
        models_dir=ctx.models,
        drop_columns=tuple(state.get("drop_columns") or ()),
    )
    try:
        outcome = ctx.executor(
            frame,
            plan_spec,
            problem_type=requirement.problem_type,
            target_column=requirement.target_column,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001 - an attempt failure is recorded, not fatal
        message = f"{type(exc).__name__}: {exc}"
        logger.warning("iteration %d failed to execute: %s", iteration, message)
        return {
            "last_execution": None,
            "last_attempt_result": None,
            "execution_failure": message,
            "verification_failure": f"the verified plan failed to execute: {message}",
            "execution_errors": [
                {
                    "node": "execute",
                    "iteration": iteration,
                    "signature": state.get("plan_signature") or "",
                    "kind": "execution",
                    "error": message,
                }
            ],
        }

    return {
        "last_execution": outcome.result,
        "last_attempt_result": outcome.attempt,
        "last_holdout_metrics": dict(outcome.holdout_metrics),
        "last_cv_metrics": {
            name: summary.model_dump(mode="json")
            for name, summary in outcome.cv_metrics.items()
        },
        "last_model_path": outcome.model_path,
        "last_best_params": dict(outcome.best_params),
        "execution_failure": None,
        "candidates": [
            {
                "source": "planner",
                "signature": state.get("plan_signature") or "",
                "plan": plan_spec.model_dump(mode="json"),
            }
        ],
    }


def evaluate(state: NPState, ctx: RunContext) -> dict:
    """Step 10: turn the measured attempt into a validation report and summary."""
    attempt_result = state.get("last_attempt_result")
    plan_spec = state.get("plan")
    if attempt_result is None or plan_spec is None:
        raise ExecutionError("evaluation was requested without a measured attempt")
    requirement = _requirement(state)
    execution = state.get("last_execution")
    validation = build_report(
        attempt=attempt_result,
        metrics=state.get("last_holdout_metrics") or {},
        model_family=plan_spec.model_family,
        weights=requirement.constraint_weights,
        constraints=requirement.constraints,
        block_diagnostics=execution.diagnostics if execution is not None else (),
    )
    stats = attempt_result.cv.get(attempt_result.primary_metric)
    summary = AttemptSummary(
        signature=state.get("plan_signature") or plan_signature(plan_spec),
        iteration=int(state.get("iteration") or 1),
        model_family=plan_spec.model_family,
        preprocessing=[step.component for step in plan_spec.preprocessing],
        feature_engineering=[step.name for step in plan_spec.feature_engineering],
        tuning=plan_spec.tuning.component,
        primary_metric=attempt_result.primary_metric,
        cv_mean=float(stats.mean) if stats is not None else 0.0,
        cv_std=float(stats.std) if stats is not None else 0.0,
        composite_score=validation.composite_score,
        source="planner",
        latency_ms_per_1k=float(attempt_result.resources.latency_ms_per_1k),
        interp_norm=validation.interp_norm,
        feasible=validation.feasible,
        constraint_results=list(validation.constraint_results),
        best_params=dict(attempt_result.best_params),
    )
    return {
        "last_validation": validation,
        "last_summary": summary,
        "attempts": [summary],
        "holdout_evaluations": int(state.get("holdout_evaluations") or 0) + 1,
        "iteration_candidates": [
            {
                "source": summary.source,
                "signature": summary.signature,
                "model_family": summary.model_family,
                "cv_mean": summary.cv_mean,
                "cv_std": summary.cv_std,
                "composite_score": validation.composite_score,
                "feasible": validation.feasible,
                "latency_ms_per_1k": summary.latency_ms_per_1k,
            }
        ],
    }


def score(state: NPState, ctx: RunContext) -> dict:
    """Step 11: record the composite score and keep the best attempt on CV."""
    summary = state.get("last_summary")
    validation = state.get("last_validation")
    attempt_result = state.get("last_attempt_result")
    plan_spec = state.get("plan")
    if summary is None or validation is None or attempt_result is None or plan_spec is None:
        raise ExecutionError("scoring was requested without a completed evaluation")
    best = state.get("best")
    candidate = BestAttempt(
        iteration=int(state.get("iteration") or 1),
        plan=plan_spec,
        summary=summary,
        validation=validation,
        attempt=attempt_result,
    )
    return {
        "best": candidate if _is_better(candidate, best) else best,
        "score_history": [float(validation.composite_score)],
    }


# --- Recording, reflection and decision ----------------------------------------------


def record(state: NPState, ctx: RunContext) -> dict:
    """Step 12: persist the experiment record and log this candidate to MLflow."""
    summary = state.get("last_summary")
    validation = state.get("last_validation")
    if summary is None or validation is None:
        raise ExecutionError("recording was requested without a completed evaluation")
    run_id = str(state["run_id"])
    updates: dict[str, Any] = {}

    tracker = ctx.tracker_client()
    mlflow_id = state.get("mlflow_run_id")
    if not mlflow_id:
        mlflow_id = tracker.start_run(
            run_id,
            name=run_id,
            params={
                "dataset": state.get("dataset_name") or "",
                "target": _requirement(state).target_column,
                "problem_type": _requirement(state).problem_type,
                "n_rows": (state.get("data_summary") or {}).get("n_rows"),
                "seed": state.get("seed"),
                "max_iterations": state.get("max_iterations"),
            },
            tags={"neuralpilot.iteration": int(state.get("iteration") or 1)},
        )
        if mlflow_id:
            updates["mlflow_run_id"] = mlflow_id

    tracker.log_metrics(
        mlflow_id,
        {
            "composite_score": validation.composite_score,
            "accuracy_norm": validation.accuracy_norm,
            "latency_norm": validation.latency_norm,
            "interp_norm": validation.interp_norm,
            "cv_mean": summary.cv_mean,
            "cv_std": summary.cv_std,
            "latency_ms_per_1k": summary.latency_ms_per_1k,
            **{f"holdout_{name}": value for name, value in validation.raw_metrics.items()},
        },
        step=int(state.get("iteration") or 1),
    )
    model_path = state.get("last_model_path")
    if model_path:
        tracker.log_artifact(mlflow_id, model_path)

    try:
        ctx.store.save(_experiment_record(cast(NPState, {**state, **updates})))
    except Exception as exc:  # noqa: BLE001 - a store failure is recorded, not fatal
        message = f"{type(exc).__name__}: {exc}"
        return {
            **updates,
            "execution_errors": [
                {
                    "node": "record",
                    "iteration": int(state.get("iteration") or 1),
                    "kind": "repository",
                    "error": message,
                }
            ],
        }
    return updates


def reflect(state: NPState, ctx: RunContext) -> dict:
    """Step 13: the Reflection Agent names the weakest block of this attempt.

    A cancellation is not checked here: the decision node turns it into a
    forced stop, so a cancelled run still records its iteration and its
    decision instead of ending silently.
    """
    validation = state.get("last_validation")
    plan_spec = state.get("plan")
    if validation is None or plan_spec is None:
        return {"reflection": None}
    iteration = int(state.get("iteration") or 1)
    try:
        reflection = reflect_agent(
            plan_spec,
            validation,
            execution=state.get("last_execution"),
            previous_attempts=state.get("attempts") or [],
            iteration=iteration,
            llm=ctx.llm,
            metadata={"run_id": state.get("run_id")},
        )
    except Exception as exc:  # noqa: BLE001 - reflection failure must not lose a best attempt
        message = f"{type(exc).__name__}: {exc}"
        logger.warning("reflection failed on iteration %d: %s", iteration, message)
        return {
            "reflection": None,
            "execution_errors": [
                {
                    "node": "reflect",
                    "iteration": iteration,
                    "kind": "agent",
                    "error": message,
                }
            ],
            "agent_decisions": [
                {
                    "agent": "reflection",
                    "iteration": iteration,
                    "outcome": "unavailable",
                    "detail": message,
                }
            ],
        }
    return {
        "reflection": reflection,
        "weakest_block_history": [reflection.weakest_block],
        "agent_decisions": [
            {
                "agent": "reflection",
                "iteration": iteration,
                "outcome": "reflected",
                "detail": (
                    f"weakest_block={reflection.weakest_block} "
                    f"action={reflection.proposed_action} "
                    f"suggestions={len(reflection.suggestions)}"
                ),
            }
        ],
    }


def decide(state: NPState, ctx: RunContext) -> dict:
    """Steps 14-15: the Decision Agent, then the deterministic guardrails."""
    iteration = int(state.get("iteration") or 1)
    max_iterations = int(state.get("max_iterations") or config.MAX_ITERATIONS)
    best = state.get("best")
    decision = decide_agent(
        iteration=iteration,
        max_iterations=max_iterations,
        scores=state.get("score_history") or [],
        weakest_blocks=state.get("weakest_block_history") or [],
        reflection=state.get("reflection"),
        best_iteration=best.iteration if best is not None else None,
        best_feasible=bool(best.validation.feasible) if best is not None else True,
        cancelled=bool(state.get("cancelled")) or ctx.is_cancelled(state.get("run_id")),
        budget_exhausted=_budget_exhausted(state),
    )
    decision = guard_decision(decision, state=state)
    log = _iteration_log(state, decision)
    updates: dict[str, Any] = {
        "decision": decision,
        "replan_requested": decision.decision == "replan",
        "last_reflection": state.get("reflection") if decision.decision == "refine" else None,
        "iteration_logs": [log],
        "agent_decisions": [
            {
                "agent": "decision",
                "iteration": iteration,
                "outcome": decision.decision,
                "detail": decision.rationale,
                "forced": bool(decision.forced),
            }
        ],
    }
    try:
        ctx.store.record_iteration(str(state["run_id"]), log)
    except Exception as exc:  # noqa: BLE001 - history is recorded as an error, not fatal
        updates["execution_errors"] = [
            {
                "node": "decide",
                "iteration": iteration,
                "kind": "repository",
                "error": f"{type(exc).__name__}: {exc}",
            }
        ]
    tracker = ctx.tracker_client()
    tracker.log_metrics(
        state.get("mlflow_run_id"),
        {"decision_forced": 1.0 if decision.forced else 0.0},
        step=iteration,
    )
    return updates


# --- Output --------------------------------------------------------------------------


def finalize(state: NPState, ctx: RunContext) -> dict:
    """Step 17: build the final report from the best completed attempt."""
    best = state.get("best")
    if best is None:
        raise ExecutionError(
            "the run has no completed attempt to finalize",
            details={"run_id": state.get("run_id")},
        )
    model_path = _final_model_path(best.iteration, state, ctx)
    decision = _ending_decision(state)
    report = build_final_report({**state, "decision": decision}, model_path=model_path)
    return {
        "model_path": model_path,
        "decision": decision,
        "final_metrics": dict(report.holdout_metrics),
        "final_report": report.model_dump(mode="json"),
        "status": "finalized",
    }


def persist(state: NPState, ctx: RunContext) -> dict:
    """Step 18: write the final report and the run's final experiment record."""
    report = state.get("final_report")
    if not report:
        raise ExecutionError("there is no final report to persist")
    run_id = str(state["run_id"])
    path = ctx.reports / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        os.replace(temporary, path)
    except OSError as exc:
        raise ExecutionError(
            f"the final report could not be written: {exc}", details={"path": str(path)}
        ) from exc

    try:
        ctx.store.save(_experiment_record(state, final=True))
    except Exception as exc:  # noqa: BLE001 - the report file is already written
        logger.warning("the final experiment record could not be saved: %s", exc)

    tracker = ctx.tracker_client()
    mlflow_id = state.get("mlflow_run_id")
    tracker.log_artifact(mlflow_id, path)
    tracker.finish(mlflow_id)
    new_failures = _new_tracking_failures(state, ctx)
    return {
        "status": "finalized",
        "final_report": report,
        **({"tracking_failures": new_failures} if new_failures else {}),
    }


def fail(state: NPState, ctx: RunContext) -> dict:
    """Record the failure, keep the best attempt and close the run's tracking."""
    message = (
        str(
            state.get("error")
            or state.get("execution_failure")
            or state.get("verification_failure")
            or ""
        ).strip()
        or _stop_message(state)
    )
    run_id = str(state.get("run_id") or "unknown")
    logger.warning("run %s failed in %s: %s", run_id, state.get("failed_node"), message)
    try:
        ctx.store.save(_experiment_record(state, failed=True, rationale=message))
    except Exception as exc:  # noqa: BLE001 - reporting the failure must not raise
        logger.warning("the failed run's record could not be saved: %s", exc)
    tracker = ctx.tracker_client()
    tracker.finish(state.get("mlflow_run_id"), failed=True)
    new_failures = _new_tracking_failures(state, ctx)
    return {
        "status": "failed",
        "error": message,
        "failed_node": state.get("failed_node") or "fail",
        **({"tracking_failures": new_failures} if new_failures else {}),
    }


# --- Helpers: control ------------------------------------------------------------------


def _stop(state: NPState, ctx: RunContext, reason: StopReason) -> dict | None:
    """A stop update when the run is cancelled, or None to continue."""
    if reason == "cancelled" and (
        ctx.is_cancelled(state.get("run_id")) or state.get("cancelled")
    ):
        return {"cancelled": True, "stop_requested": "cancelled"}
    if reason == "budget" and _budget_exhausted(state):
        return {"stop_requested": "budget"}
    if reason == "iteration_cap":
        iteration = int(state.get("iteration") or 0)
        max_iterations = int(state.get("max_iterations") or config.MAX_ITERATIONS)
        if iteration > max_iterations:
            return {"stop_requested": "iteration_cap"}
    return None


def _budget_exhausted(state: NPState) -> bool:
    started = state.get("budget_started_at")
    budget = state.get("budget_s")
    if not started or not budget:
        return False
    return float(time.time()) - float(started) >= float(budget)


def _stop_message(state: NPState) -> str:
    reason = str(state.get("stop_requested") or "")
    if reason == "cancelled":
        return "the run was cancelled before any attempt completed"
    if reason == "budget":
        return "the run's compute budget was exhausted before any attempt completed"
    if reason == "iteration_cap":
        return "the run stopped at its iteration cap without a completed attempt"
    return "the run stopped without a completed attempt"


# --- Helpers: plans ----------------------------------------------------------------------


def _fallback(
    state: NPState,
    requirement: RequirementSpec,
    *,
    reason: str,
    error: str | None = None,
) -> dict:
    """Build and record the deterministic fallback plan."""
    plan_spec = deterministic_plan(
        requirement,
        n_unique=int(state.get("categorical_cardinality") or 0),
        iteration=int(state.get("iteration") or 1),
    )
    updates: dict[str, Any] = {
        "candidate_plan": plan_spec,
        "plan_source": "deterministic_fallback",
        "iteration_fallbacks": [
            *list(state.get("iteration_fallbacks") or []),
            {
                "category": "plan",
                "requested": "planner",
                "selected": "deterministic_fallback",
                "reason": _trim(reason, 500),
            },
        ],
        "agent_decisions": [
            {
                "agent": "planning",
                "iteration": int(state.get("iteration") or 1),
                "outcome": "fallback",
                "detail": _trim(reason, 500),
            }
        ],
    }
    if error is not None:
        updates["execution_errors"] = [
            {
                "node": "plan",
                "iteration": int(state.get("iteration") or 1),
                "kind": "agent",
                "error": error,
            }
        ]
    return updates


# --- Helpers: requirements ----------------------------------------------------------------


def _requirement(state: NPState) -> RequirementSpec:
    requirement = state.get("requirement")
    if requirement is None:
        raise ExecutionError("the run has no requirement specification yet")
    return requirement


def _column_names(state: NPState) -> list[str]:
    columns = (state.get("meta_features") or {}).get("columns") or []
    return [str(item["name"]) for item in columns if isinstance(item, dict) and item.get("name")]


def _match_column(answer: str, names: list[str]) -> str | None:
    """The dataset column the answer names, or None when it names none uniquely."""
    text = str(answer or "").strip().strip("\"'` ")
    if not text:
        return None
    lowered = text.lower()
    for name in names:
        if name.lower() == lowered:
            return name
    mentioned = [name for name in names if name.lower() in lowered]
    return mentioned[0] if len(mentioned) == 1 else None


def _ask_again(names: list[str]) -> str:
    listing = ", ".join(repr(name) for name in names[:_QUESTION_COLUMNS])
    return (
        "That answer does not name a column in this dataset. Which column should be "
        f"predicted? The columns start with: {listing or '(none)'}."
    )


def _requirement_with_target(
    requirement: RequirementSpec, column: str, meta: dict
) -> RequirementSpec:
    """The requirement re-stated with the target the user confirmed."""
    column_meta = next(
        (
            item
            for item in meta.get("columns") or []
            if isinstance(item, dict) and str(item.get("name")) == column
        ),
        {},
    )
    n_unique = int(column_meta.get("n_unique") or 0)
    problem_type = requirement.problem_type
    if column_meta.get("is_categorical"):
        problem_type = "classification"
    elif n_unique > config.TARGET_MAX_CLASSES:
        problem_type = "regression"
    primary = requirement.primary_metric if problem_type == requirement.problem_type else None
    return requirement.model_copy(
        update={
            "target_column": column,
            "target_confidence": 1.0,
            "problem_type": problem_type,
            "primary_metric": primary,
            "assumptions": _unique(
                [
                    *requirement.assumptions,
                    f"the user confirmed target column '{column}' when asked",
                ]
            ),
        }
    )


def _split_strategy(requirement: RequirementSpec) -> str:
    if requirement.time_column:
        return "time"
    if requirement.group_column:
        return "group"
    return "stratified" if requirement.problem_type == "classification" else "random"


def _leakage_drops(quality: dict) -> list[str]:
    if str(config.LEAKAGE_ACTION).strip().lower() != "drop":
        return []
    return sorted(
        {
            str(item["column"])
            for item in quality.get("leakage_suspects") or []
            if isinstance(item, dict) and item.get("column")
        }
    )


# --- Helpers: execution and scoring ---------------------------------------------------


def _attempt_id(run_id: str, iteration: int) -> str:
    """The engine's per-attempt run id, which is also its model filename."""
    return f"{run_id}-i{int(iteration)}"


def _ending_decision(state: NPState) -> Any:
    """The decision the run ends with.

    A run can reach `finalize` without the decide node (a fallback plan that is
    itself rejected, a cancellation during setup, an exhausted retry budget).
    Such a run gets an explicit forced stop, so its report never claims a
    continue decision it did not act on.
    """
    from ..schemas import DecisionOutput

    decision = state.get("decision")
    if decision is not None and decision.decision in ("accept", "stop"):
        return decision
    reason = state.get("stop_requested")
    rationale = (
        "the run stopped because no further plan could be verified or executed; "
        "the best completed attempt is kept"
        if reason not in ("cancelled", "budget", "iteration_cap")
        else f"the run stopped ({reason}) and keeps its best completed attempt"
    )
    return DecisionOutput(decision="stop", rationale=rationale, forced=True)


def _is_better(candidate: BestAttempt, best: BestAttempt | None) -> bool:
    """A feasible attempt beats an infeasible one; otherwise the higher CV wins."""
    if best is None:
        return True
    if candidate.validation.feasible != best.validation.feasible:
        return bool(candidate.validation.feasible)
    return float(candidate.summary.cv_mean) > float(best.summary.cv_mean)


# --- Helpers: records and logs --------------------------------------------------------


def _iteration_log(state: NPState, decision: Any) -> IterationLog:
    validation = state.get("last_validation")
    summary = state.get("last_summary")
    execution = state.get("last_execution")
    reflection = state.get("reflection")
    plan_spec = state.get("plan")
    return IterationLog(
        iteration=int(state.get("iteration") or 1),
        plan_summary=plan_summary(plan_spec) if plan_spec is not None else {},
        composite_score=float(validation.composite_score) if validation else 0.0,
        accuracy_norm=float(validation.accuracy_norm) if validation else 0.0,
        latency_norm=float(validation.latency_norm) if validation else 0.0,
        interp_norm=float(validation.interp_norm) if validation else 0.0,
        weakest_block=reflection.weakest_block if reflection is not None else "",
        decision=decision.decision,
        decision_rationale=decision.rationale,
        decision_forced=bool(decision.forced),
        fallbacks=list(state.get("iteration_fallbacks") or []),
        verification_warnings=list(state.get("verification_warnings") or []),
        signature=state.get("plan_signature") or "",
        plan_source=state.get("plan_source") or "planner",
        primary_metric=summary.primary_metric if summary is not None else "",
        cv_mean=float(summary.cv_mean) if summary is not None else 0.0,
        cv_std=float(summary.cv_std) if summary is not None else 0.0,
        latency_ms_per_1k=float(summary.latency_ms_per_1k) if summary is not None else 0.0,
        plan_adjustments=list(execution.plan_adjustments) if execution is not None else [],
        candidates=list(state.get("iteration_candidates") or []),
    )


def _experiment_record(
    state: NPState, *, final: bool = False, failed: bool = False, rationale: str | None = None
):
    """The run row for the experiment store, from the best or last attempt."""
    best = state.get("best")
    validation = best.validation if best is not None else state.get("last_validation")
    summary = best.summary if best is not None else state.get("last_summary")
    plan_spec = best.plan if best is not None else state.get("plan")
    attempt = best.attempt if best is not None else state.get("last_attempt_result")
    decision = state.get("decision")
    reflection = state.get("reflection")
    final_decision = decision.decision if decision is not None else ("stop" if failed else None)
    if final and decision is not None:
        final_decision = decision.decision
    return ExperimentRecord(
        run_id=str(state.get("run_id") or "unknown"),
        dataset_name=str(state.get("dataset_name") or ""),
        meta_features=dict(state.get("meta_features") or {}),
        dataset_fingerprint=state.get("dataset_fingerprint"),
        plan=plan_spec.model_dump(mode="json") if plan_spec is not None else {},
        model_family=plan_spec.model_family if plan_spec is not None else None,
        model_config=dict(attempt.best_params) if attempt is not None else {},
        metrics=dict(validation.raw_metrics) if validation is not None else {},
        cv_metrics=dict(state.get("last_cv_metrics") or {}),
        composite_score=validation.composite_score if validation is not None else None,
        accuracy_norm=validation.accuracy_norm if validation is not None else None,
        latency_norm=validation.latency_norm if validation is not None else None,
        interp_norm=validation.interp_norm if validation is not None else None,
        primary_metric=summary.primary_metric if summary is not None else None,
        latency_ms_per_1k=summary.latency_ms_per_1k if summary is not None else None,
        weakest_block=reflection.weakest_block if reflection is not None else None,
        final_decision=final_decision,
        decision_rationale=rationale or (decision.rationale if decision is not None else None),
        feasible=validation.feasible if validation is not None else None,
        constraint_results=[
            result.model_dump(mode="json")
            for result in (validation.constraint_results if validation is not None else [])
        ],
        model_path=state.get("model_path") or state.get("last_model_path"),
    )


def _final_model_path(iteration: int, state: NPState, ctx: RunContext) -> str:
    """Save the best iteration's fitted model as ``runs/models/<run_id>.joblib``."""
    run_id = str(state["run_id"])
    source = ctx.models / f"{_attempt_id(run_id, iteration)}.joblib"
    if not source.is_file() and state.get("last_model_path"):
        candidate = Path(str(state["last_model_path"]))
        if candidate.is_file() and int(state.get("iteration") or 0) == int(iteration):
            source = candidate
    if not source.is_file():
        raise ExecutionError(
            "the best attempt's fitted model was not found on disk",
            details={"expected": str(source), "run_id": run_id},
        )
    target = ctx.models / f"{run_id}.joblib"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(source, target)
    except OSError as exc:  # pragma: no cover - filesystem failure
        raise ExecutionError(
            f"the best model could not be saved: {exc}", details={"path": str(target)}
        ) from exc
    return str(target)


def _new_tracking_failures(state: NPState, ctx: RunContext) -> list[dict[str, str]]:
    failures = ctx.tracker_failures()
    recorded = len(state.get("tracking_failures") or [])
    return failures[recorded:] if len(failures) > recorded else []


def _dedupe_records(records: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for record in records:
        key = repr(sorted((str(k), str(v)) for k, v in record.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def _trim(text: Any, limit: int = 200) -> str:
    value = str(text or "").strip()
    return value if len(value) <= limit else value[: limit - 1] + "…"


