"""Graph state for one NeuralPilot run.

Everything in `NPState` is a primitive, a dict or a Pydantic model, so the
SQLite checkpointer can save it after every node. DataFrames, prepared
splits and fitted pipelines never go into state; nodes fetch the dataset from
`graph.resources` by path, and the engine writes fitted pipelines to
``runs/models``.

Fields marked "appended" use a reducer: a node returns only the new items
and LangGraph adds them to the list. That keeps one record per iteration of
attempts, scores, agent decisions, verification failures, execution errors and
fallbacks, across a resume as well as within one process.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from ..schemas import (
    AttemptResult,
    AttemptSummary,
    BestAttempt,
    CandidatePlan,
    DecisionOutput,
    ExecutionResult,
    IterationLog,
    PlanSpec,
    ReflectionOutput,
    RequirementSpec,
    SplitSpec,
    UnsupportedRecommendation,
    ValidationReport,
)

RunStatus = Literal["running", "awaiting_clarification", "finalized", "failed"]
StopReason = Literal["cancelled", "budget", "iteration_cap"]


class NPState(TypedDict, total=False):
    # --- identity and inputs (set once when the run is created) ---
    run_id: str
    dataset_path: str
    dataset_name: str
    dataset_fingerprint: str
    load_report: dict
    user_goal: str
    seed: int
    budget_s: float  # wall-clock budget, counted from data preparation
    max_iterations: int
    status: RunStatus

    # --- requirement understanding and clarification ---
    requirement: RequirementSpec | None
    clarification_question: str | None
    clarification_rounds: int
    clarification_answer: str | None
    clarification_resolved: bool | None
    clarification_failed: str | None

    # --- prepared data (summaries only) ---
    data_summary: dict
    data_notes: list[str]
    data_quality: dict
    categorical_cardinality: int | None
    meta_features: dict  # DatasetMetaFeatures as a dict, target-aware after prepare
    split_spec: SplitSpec | None
    drop_columns: list[str]
    budget_started_at: float  # epoch seconds

    # --- knowledge ---
    similar_experiments: list[dict]  # [{"run_id", "similarity", ...}]
    knowledge_passages: list[dict]  # documentation passages the planner may cite (Phase 8)

    # --- planning (reset at the start of every iteration) ---
    plan_attempt: int
    duplicate_rejections: int
    plan_rejection: str | None
    failed_plan: PlanSpec | None
    verification_failure: str | None
    candidate_plan: PlanSpec | None  # planner output, not yet checked
    plan: PlanSpec | None  # verified, resolved and not a repeat: ready to execute
    plan_signature: str
    plan_source: str  # "planner" or "deterministic_fallback"
    verification_warnings: list[str]
    candidates: list[CandidatePlan] | None  # plans executed this iteration
    iteration_fallbacks: list[dict]  # fallbacks recorded for the current iteration
    fallback_plan_requested: bool
    # appended: one record per component that could not be used as requested
    unsupported_recommendations: Annotated[list[UnsupportedRecommendation], operator.add]

    # --- carried from one iteration to the next ---
    previous_plan: PlanSpec | None
    last_reflection: ReflectionOutput | None  # only kept after a "refine"
    replan_requested: bool

    # --- execution, evaluation and validation ---
    attempts: Annotated[list[AttemptSummary], operator.add]  # appended
    score_history: Annotated[list[float], operator.add]  # appended
    weakest_block_history: Annotated[list[str], operator.add]  # appended
    iteration_logs: Annotated[list[IterationLog], operator.add]  # appended
    last_execution: ExecutionResult | None  # the planner's plan this iteration
    last_attempt_result: AttemptResult | None
    last_validation: ValidationReport | None
    last_holdout_metrics: dict[str, float]
    last_cv_metrics: dict[str, dict]
    last_model_path: str | None  # per-attempt artifact written by the engine
    last_best_params: dict
    last_summary: AttemptSummary | None
    execution_failure: str | None
    iteration_candidates: list[dict]  # per-candidate outcomes this iteration
    reflection: ReflectionOutput | None  # this iteration's reflection
    best: BestAttempt | None

    # --- control ---
    iteration: int  # completed iterations
    decision: DecisionOutput | None
    cancelled: bool
    stop_requested: str | None  # "cancelled" | "budget" | "iteration_cap"
    # appended: everything the run rejected or could not do, for the report
    seen_signatures: Annotated[list[str], operator.add]
    verification_failures: Annotated[list[dict], operator.add]
    execution_errors: Annotated[list[dict], operator.add]
    tracking_failures: Annotated[list[dict], operator.add]
    agent_decisions: Annotated[list[dict], operator.add]

    # --- output ---
    mlflow_run_id: str | None  # parent run in the MLflow tracking store
    holdout_evaluations: int
    model_path: str | None  # the final, best-attempt model
    final_metrics: dict | None
    final_report: dict | None
    error: str | None
    failed_node: str | None


# Types the checkpointer may rebuild from msgpack. Listing them keeps
# deserialisation to known classes instead of "anything importable".
# `graph.build.checkpoint_allowlist` also allows every model defined in
# `schemas.py`, because a nested model (a PlanSpec inside an AttemptSummary, a
# SplitSpec inside an AttemptResult) is encoded under its own type.
CHECKPOINT_TYPES = (
    AttemptSummary,
    BestAttempt,
    CandidatePlan,
    DecisionOutput,
    ExecutionResult,
    IterationLog,
    PlanSpec,
    ReflectionOutput,
    RequirementSpec,
    UnsupportedRecommendation,
    ValidationReport,
)


def plan_reset() -> dict:
    """Per-iteration planning and execution fields, cleared before each plan."""
    return {
        "plan_attempt": 0,
        "duplicate_rejections": 0,
        "plan_rejection": None,
        "failed_plan": None,
        "verification_failure": None,
        "candidate_plan": None,
        "plan": None,
        "plan_signature": "",
        "plan_source": "planner",
        "verification_warnings": [],
        "candidates": None,
        "iteration_candidates": [],
        "iteration_fallbacks": [],
        "fallback_plan_requested": False,
        "execution_failure": None,
        "last_execution": None,
        "last_attempt_result": None,
        "last_validation": None,
        "last_holdout_metrics": {},
        "last_cv_metrics": {},
        "last_model_path": None,
        "last_best_params": {},
        "last_summary": None,
        "reflection": None,
    }
