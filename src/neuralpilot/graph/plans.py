"""Deterministic helpers for plans: signatures, summaries and the fallback plan.

A plan's *signature* is a digest of the configuration that determines what the
engine measures: the resolved preprocessing components and their parameters,
the feature-engineering steps, the model family and the tuner with its trial
budget. Rationales and evidence ids are excluded, so a re-worded plan that
changes nothing is still recognised as a repeat and rejected instead of being
executed twice.

The signature is always computed on the *resolved* plan (after registry
substitution), because that is the pipeline the engine actually runs.

`deterministic_plan` is the last-resort plan built from registry defaults when
the planner cannot produce a plan that passes verification. It is a pure
function of the requirement and the dataset's cardinality, so the same failing
run always falls back to the same safe baseline.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import pandas as pd

from .. import config, registry
from ..schemas import (
    PlanSpec,
    PreprocessingStep,
    ProblemType,
    RequirementSpec,
    TuningStrategy,
    WeakestBlock,
)

__all__ = [
    "categorical_cardinality",
    "deterministic_plan",
    "plan_signature",
    "plan_summary",
    "resolved_plan",
    "restore_except",
]


def _params(params: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): params[key] for key in sorted(params)}


def plan_signature(plan: PlanSpec) -> str:
    """A stable digest of the configuration the engine will execute."""
    payload = {
        "preprocessing": [
            [step.category, step.component, _params(step.params)]
            for step in plan.preprocessing
        ],
        "feature_engineering": [
            [step.name, _params(step.params)] for step in plan.feature_engineering
        ],
        "model_family": plan.model_family,
        "tuning": [plan.tuning.component, int(plan.tuning.n_trials)],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def plan_summary(plan: PlanSpec) -> dict[str, Any]:
    """A compact, JSON-safe description of a plan for logs and reports."""
    return {
        "signature": plan_signature(plan),
        "model_family": plan.model_family,
        "preprocessing": [
            {"category": step.category, "component": step.component, "params": _params(step.params)}
            for step in plan.preprocessing
        ],
        "feature_engineering": [
            {"name": step.name, "params": _params(step.params)}
            for step in plan.feature_engineering
        ],
        "tuning": {"component": plan.tuning.component, "n_trials": int(plan.tuning.n_trials)},
        "iteration": int(plan.iteration),
        "rationale": plan.rationale,
    }


def categorical_cardinality(frame: pd.DataFrame, target_column: str | None) -> int:
    """Widest categorical feature's cardinality, excluding the target."""
    widest = 0
    for name in frame.columns:
        if name == target_column:
            continue
        series = frame[name]
        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or pd.api.types.is_bool_dtype(series)
        ):
            widest = max(widest, int(series.nunique(dropna=True)))
    return widest


def resolved_plan(
    plan: PlanSpec, *, problem_type: ProblemType, n_unique: int
) -> tuple[PlanSpec, list[dict[str, Any]]]:
    """The plan the engine can execute, plus the substitutions made to get it."""
    return registry.resolve_plan_components(
        plan, n_unique=n_unique, problem_type=problem_type
    )


def restore_except(
    plan: PlanSpec, previous: PlanSpec, weakest_block: WeakestBlock
) -> tuple[PlanSpec, str]:
    """Copy every block except ``weakest_block`` from ``previous``.

    The Planning Agent already enforces this for a refinement; this is the
    orchestrator's own second check, so a refinement can never smuggle in a
    change to a block the reflection did not diagnose.
    """
    blocks = {
        "preprocessing": ("preprocessing",),
        "feature_engineering": ("feature_engineering",),
        "model_family": ("model_family",),
        "hyperparameters": ("tuning",),
    }[weakest_block]
    allowed = set(blocks)
    updated = {
        "preprocessing": plan.preprocessing,
        "feature_engineering": plan.feature_engineering,
        "model_family": plan.model_family,
        "tuning": plan.tuning,
    }
    for field in ("preprocessing", "feature_engineering", "model_family", "tuning"):
        if field not in allowed:
            updated[field] = getattr(previous, field)
    return plan.model_copy(update=updated), (
        f"only the '{weakest_block}' block may change on a refinement, so "
        "every other block was restored from the previous plan"
    )


def deterministic_plan(
    requirement: RequirementSpec, *, n_unique: int, iteration: int = 0
) -> PlanSpec:
    """The safe baseline plan built from registry defaults.

    One encoder chosen by cardinality, the default scaler, the default model
    family for the task and a bounded Optuna random search. No feature
    engineering: it is optional and dataset-specific, and the fallback must not
    introduce a step that can fail.
    """
    encoder, encoder_reason = registry.default_encoder(int(n_unique))
    _, scaler_reason = registry.default_scaler()
    model, model_reason = registry.default_model(requirement.problem_type)
    _, tuner_reason = registry.default_tuner()
    return PlanSpec(
        preprocessing=[
            PreprocessingStep(
                category="encoder",
                component=encoder,
                params={},
                rationale=encoder_reason,
            ),
            PreprocessingStep(
                category="scaler",
                component="StandardScaler",
                params={},
                rationale=scaler_reason,
            ),
        ],
        feature_engineering=[],
        model_family=model,
        tuning=TuningStrategy(
            component="OptunaRandom",
            n_trials=min(10, config.HPO_MAX_TRIALS),
            rationale=tuner_reason,
        ),
        rationale=(
            "deterministic fallback plan: registry defaults for the task type, "
            f"used because the planner did not produce a verifiable plan ({model_reason})"
        ),
        iteration=int(iteration),
    )
