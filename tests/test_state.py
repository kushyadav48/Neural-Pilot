"""The shared run state: fields, per-iteration reset and checkpoint types.

`NPState` is a TypedDict, so validation happens through the Pydantic models it
holds. These tests pin the fields the phase requires and guard the two things a
checkpointed state cannot survive without: replicable types and reset planning
fields.
"""

import operator
from typing import get_type_hints

from neuralpilot.graph.state import CHECKPOINT_TYPES, NPState, plan_reset
from neuralpilot.schemas import (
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

# Everything a run must carry, in the words of the phase's run-state contract.
REQUIRED_FIELDS = (
    "run_id",  # run id
    "meta_features",  # dataset metadata
    "user_goal",  # user objective
    "requirement",  # requirement specification
    "plan",  # current pipeline plan
    "last_execution",  # execution results
    "iteration_logs",  # iteration history
    "score_history",  # validation scores
    "last_validation",  # validation report
    "attempts",  # executed plans fed back to the planner
    "reflection",  # agent responses
    "decision",  # current decision
    "model_path",  # final model artifact reference
)


HINTS = get_type_hints(NPState, include_extras=True)


def test_state_has_every_field_the_phase_requires():
    annotations = HINTS
    missing = [name for name in REQUIRED_FIELDS if name not in annotations]
    assert missing == []


def test_appended_lists_use_the_operator_add_reducer():
    hints = HINTS
    for name in ("attempts", "score_history", "weakest_block_history", "iteration_logs"):
        metadata = getattr(hints[name], "__metadata__", ())
        assert operator.add in metadata, f"{name} must be append-only"


def test_plan_reset_clears_exactly_the_per_iteration_fields():
    reset = plan_reset()
    assert set(reset) == {
        # Phase 1-6 planning fields
        "plan_attempt",
        "duplicate_rejections",
        "plan_rejection",
        "failed_plan",
        "verification_failure",
        "candidate_plan",
        "plan",
        "plan_source",
        "verification_warnings",
        "candidates",
        "iteration_candidates",
        # Phase 7: the verified plan's identity, the iteration's fallbacks and
        # the measured outcome the loop carries between nodes.
        "plan_signature",
        "iteration_fallbacks",
        "fallback_plan_requested",
        "execution_failure",
        "last_execution",
        "last_attempt_result",
        "last_validation",
        "last_holdout_metrics",
        "last_cv_metrics",
        "last_model_path",
        "last_best_params",
        "last_summary",
        "reflection",
    }
    assert reset["plan_attempt"] == 0 and reset["duplicate_rejections"] == 0
    assert reset["plan"] is None and reset["candidate_plan"] is None
    assert reset["plan_source"] == "planner"
    assert reset["verification_warnings"] == [] and reset["iteration_candidates"] == []
    assert reset["plan_signature"] == "" and reset["iteration_fallbacks"] == []
    assert reset["last_validation"] is None and reset["reflection"] is None


def test_a_new_iteration_keeps_history_and_drops_the_last_plan():
    state = {
        "run_id": "run-1",
        "plan": PlanSpec(preprocessing=[], model_family="RandomForest", tuning={}),
        "attempts": [AttemptSummary(
            signature="sig",
            iteration=1,
            model_family="RandomForest",
            preprocessing=[],
            feature_engineering=[],
            tuning="OptunaRandom",
            primary_metric="f1_weighted",
            cv_mean=0.8,
            cv_std=0.01,
            composite_score=0.8,
        )],
        "score_history": [0.8],
        "verification_warnings": ["n_features > n_rows / 10"],
        "plan_attempt": 2,
    }
    fresh = {**state, **plan_reset()}
    assert fresh["plan"] is None and fresh["plan_attempt"] == 0
    assert fresh["verification_warnings"] == []
    assert fresh["score_history"] == [0.8] and len(fresh["attempts"]) == 1


def test_checkpoint_types_cover_every_model_the_state_stores():
    assert set(CHECKPOINT_TYPES) == {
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
    }


def test_a_state_survives_a_schema_dump_and_reload():
    requirement = RequirementSpec(
        target_column="churn",
        target_confidence=0.9,
        problem_type="classification",
        constraint_weights={"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        weight_confidence=0.5,
    )
    state: NPState = {
        "run_id": "run-1",
        "user_goal": "predict churn",
        "seed": 42,
        "requirement": requirement,
    }
    dumped = {
        key: value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        for key, value in state.items()
    }
    assert RequirementSpec.model_validate(dumped["requirement"]) == requirement
