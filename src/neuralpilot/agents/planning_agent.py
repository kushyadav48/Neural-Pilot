"""Planning Agent (§3.2, §4.2, Phase 6).

It designs one complete, executable pipeline — preprocessing, feature
engineering, model family and tuning — from the requirement spec, the dataset
metadata, similar past experiments, the attempts already measured and the
retrieved documentation passages.

Everything the LLM names is checked against the deterministic registry before
the plan leaves this module:

- an unregistered component is recorded as an `UnsupportedRecommendation`
  (reason ``not_in_registry``) so verification and substitution can report it;
- invalid parameters are dropped, parameter by parameter, and noted;
- the tuning trial count is clamped to `config.HPO_MAX_TRIALS`;
- `evidence_ids` are limited to the passages that were actually retrieved;
- on a refinement only the reflected block may change: every other block is
  copied from the previous plan, exactly as the reference requires.

The agent never sees raw rows and never writes or executes code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .. import config, registry
from ..llm_langchain import StructuredCaller, call_structured
from ..schemas import (
    AttemptSummary,
    PlanSpec,
    ReflectionOutput,
    RequirementSpec,
    UnsupportedRecommendation,
    WeakestBlock,
)
from . import _view

__all__ = ["PlanningOutput", "SYSTEM_PROMPT", "generate_plan"]

SYSTEM_PROMPT = (
    "You are the Planning Agent of Neural Pilot.\n"
    "You design one complete, executable machine-learning pipeline for a user's tabular\n"
    "dataset. You may only name components from the registry included in the request.\n"
    "Rules:\n"
    "- preprocessing: add an 'encoder' step for categorical features and a 'scaler' step\n"
    "  for numeric features; use component names exactly as the registry spells them.\n"
    "- feature_engineering is optional; add a step only when it can help this dataset.\n"
    "- model_family must be one registry family that fits the task type.\n"
    "- tuning names one registry tuner; keep n_trials within the engine's cap.\n"
    "- Every step and the plan itself carry a one-sentence rationale that cites the\n"
    "  dataset meta-feature, the similar run or the documentation it rests on.\n"
    "- Never propose a configuration that the measured attempts already show; prefer a\n"
    "  change that addresses the weakness they describe.\n"
    "- evidence_ids may only cite documentation passages included in the request.\n"
    "You never write or execute code and never see raw data rows.\n"
    "Reply with one JSON object matching the PlanSpec schema."
)

_TOP_SIMILAR = 5
_TOP_ATTEMPTS = 8
_PASSAGE_CHARS = 800

# On a refinement, these blocks are restored from the previous plan.
_RESTORED: dict[str, tuple[str, ...]] = {
    "preprocessing": ("feature_engineering", "model_family", "tuning"),
    "feature_engineering": ("preprocessing", "model_family", "tuning"),
    "model_family": ("preprocessing", "feature_engineering", "tuning"),
    "hyperparameters": ("preprocessing", "feature_engineering", "model_family"),
}


@dataclass(frozen=True)
class PlanningOutput:
    """The plan plus everything deterministic guards changed or rejected."""

    plan: PlanSpec
    unsupported: list[UnsupportedRecommendation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def generate_plan(
    requirement: RequirementSpec,
    meta_features: Any,
    *,
    goal: str = "",
    similar_experiments: Sequence[Mapping[str, Any]] = (),
    previous_attempts: Sequence[AttemptSummary] = (),
    unsupported_recommendations: Sequence[UnsupportedRecommendation] = (),
    knowledge_passages: Sequence[Mapping[str, Any]] = (),
    previous_plan: PlanSpec | None = None,
    reflection: ReflectionOutput | None = None,
    iteration: int = 1,
    verification_feedback: str | None = None,
    llm: StructuredCaller | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> PlanningOutput:
    """Design one plan for ``iteration`` and check it against the registry.

    ``verification_feedback`` is the reason the previous plan was rejected by
    deterministic verification or could not be executed; an orchestrator
    retrying the planner passes it so the next plan is not the same plan again.
    """
    caller = llm or call_structured
    data = _view.meta_dict(meta_features)
    prompt = _prompt(
        requirement,
        data,
        goal=goal,
        similar_experiments=similar_experiments,
        previous_attempts=previous_attempts,
        unsupported_recommendations=unsupported_recommendations,
        knowledge_passages=knowledge_passages,
        previous_plan=previous_plan,
        reflection=reflection,
        iteration=iteration,
        verification_feedback=verification_feedback,
    )
    reply = caller(
        prompt,
        PlanSpec,
        system=SYSTEM_PROMPT,
        metadata={"agent": "planning", "iteration": iteration, **dict(metadata or {})},
    )
    candidate = reply.model_copy(update={"iteration": iteration})
    plan, unsupported, notes = _normalize(candidate, iteration=iteration)

    if reflection is not None:
        if previous_plan is None:
            notes.append(
                "a refinement was requested without a previous plan, so the plan "
                "was used as proposed"
            )
        else:
            plan, note = _restrict(plan, previous_plan, reflection.weakest_block)
            notes.append(note)

    plan, evidence_note = _evidence(plan, knowledge_passages)
    if evidence_note:
        notes.append(evidence_note)

    return PlanningOutput(plan=plan, unsupported=unsupported, notes=notes)


# --- Prompt -----------------------------------------------------------------------


def _prompt(
    requirement: RequirementSpec,
    data: Mapping[str, Any],
    *,
    goal: str,
    similar_experiments: Sequence[Mapping[str, Any]],
    previous_attempts: Sequence[AttemptSummary],
    unsupported_recommendations: Sequence[UnsupportedRecommendation],
    knowledge_passages: Sequence[Mapping[str, Any]],
    previous_plan: PlanSpec | None,
    reflection: ReflectionOutput | None,
    iteration: int,
    verification_feedback: str | None = None,
) -> str:
    sections = [
        f"Prediction goal:\n{goal.strip() or '(no goal text was given)'}",
        _view.json_block(
            "Requirement specification:",
            requirement.model_dump(mode="json"),
        ),
        _view.json_block("Dataset metadata (column summaries, no raw rows):", data),
        _registry_section(),
        _view.json_block(
            "Similar past experiments (plan and measured score):",
            [_similar(item) for item in similar_experiments[:_TOP_SIMILAR]],
        ),
        _view.json_block(
            "Attempts already measured in this run (do not repeat one):",
            [_attempt(item) for item in previous_attempts[-_TOP_ATTEMPTS:]],
        ),
        _view.json_block(
            "Components requested before that the registry could not use:",
            [_unsupported(item) for item in unsupported_recommendations],
        ),
        _view.json_block(
            "Documentation passages (cite by id):",
            [_passage(item) for item in knowledge_passages[:_MAX_PASSAGES]],
        ),
        f"This is iteration {iteration}. Return one PlanSpec JSON object.",
    ]
    if reflection is not None:
        sections.insert(
            0,
            _refinement_block(reflection, previous_plan),
        )
    if verification_feedback:
        sections.append(
            "Deterministic verification rejected the previous plan, so this plan must "
            f"change: {verification_feedback}"
        )
    return "\n\n".join(sections)


_MAX_PASSAGES = config.RAG_MAX_PASSAGES


def _registry_section() -> str:
    lines = ["Registry names the plan may use:"]
    for category in ("encoder", "scaler", "model_family", "tuner", "feature_engineering"):
        lines.append(f"- {category}: {', '.join(registry.component_names(category))}")
    return "\n".join(lines)


def _refinement_block(
    reflection: ReflectionOutput, previous_plan: PlanSpec | None
) -> str:
    block = reflection.weakest_block
    lines = [
        f"This is a refinement of iteration {previous_plan.iteration if previous_plan else 0}.",
        f"Only the '{block}' block may change; every other block must be copied unchanged.",
        f"Weakest block: {block}",
        f"Why it is weak: {reflection.rationale}",
    ]
    if reflection.diagnosis:
        lines.append(f"Diagnosis: {reflection.diagnosis}")
    if previous_plan is not None:
        lines.append(
            _view.json_block(
                "Previous plan (the blocks that may not change):",
                previous_plan.model_dump(mode="json"),
            )
        )
    return "\n".join(lines)


def _similar(item: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("run_id", "similarity", "plan", "plan_summary", "composite_score")
    return {key: item[key] for key in keys if key in item}


def _attempt(item: AttemptSummary) -> dict[str, Any]:
    return {
        "signature": item.signature,
        "iteration": item.iteration,
        "model_family": item.model_family,
        "preprocessing": list(item.preprocessing),
        "feature_engineering": list(item.feature_engineering),
        "tuning": item.tuning,
        "cv_mean": item.cv_mean,
        "cv_std": item.cv_std,
        "composite_score": item.composite_score,
        "feasible": item.feasible,
    }


def _unsupported(item: UnsupportedRecommendation) -> dict[str, Any]:
    return {
        "iteration": item.iteration,
        "requested": item.requested,
        "category": item.category,
        "reason": item.reason,
        "alternative_used": item.alternative_used,
    }


def _passage(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "title": item.get("title"),
        "text": _view.truncate(
            item.get("text") or item.get("snippet") or item.get("content"), _PASSAGE_CHARS
        ),
    }


# --- Deterministic guards ---------------------------------------------------------


def _normalize(
    plan: PlanSpec, *, iteration: int
) -> tuple[PlanSpec, list[UnsupportedRecommendation], list[str]]:
    unsupported: list[UnsupportedRecommendation] = []
    notes: list[str] = []

    steps = []
    for step in plan.preprocessing:
        if not registry.is_registered(step.category, step.component):
            unsupported.append(
                _record(iteration, step.component, step.category, alternative=None)
            )
            notes.append(
                f"'{step.component}' is not a registered {step.category}; the engine "
                "will substitute its deterministic fallback"
            )
            steps.append(step)
            continue
        params, problems = _valid_params(step.category, step.component, step.params)
        if problems:
            notes.extend(f"dropped from '{step.component}': {problem}" for problem in problems)
            step = step.model_copy(update={"params": params})
        steps.append(step)

    features = []
    for feature_step in plan.feature_engineering:
        if not registry.is_feature_engineering(feature_step.name):
            unsupported.append(
                _record(iteration, feature_step.name, "feature_engineering", alternative=None)
            )
            notes.append(
                f"'{feature_step.name}' is not a registered feature-engineering operation; "
                "the engine will skip it with a diagnostic"
            )
            features.append(feature_step)
            continue
        params, problems = _valid_params(
            "feature_engineering", feature_step.name, feature_step.params
        )
        if problems:
            notes.extend(
                f"dropped from '{feature_step.name}': {problem}" for problem in problems
            )
            feature_step = feature_step.model_copy(update={"params": params})
        features.append(feature_step)

    if not registry.is_registered("model_family", plan.model_family):
        unsupported.append(
            _record(iteration, plan.model_family, "model_family", alternative=None)
        )
        notes.append(
            f"'{plan.model_family}' is not a registered model family; the engine "
            "will substitute its deterministic fallback"
        )

    tuning = plan.tuning
    if not registry.is_registered("tuner", tuning.component):
        unsupported.append(
            _record(iteration, tuning.component, "tuner", alternative=None)
        )
        notes.append(
            f"'{tuning.component}' is not a registered tuner; the engine will "
            "substitute its deterministic fallback"
        )
    trials = min(max(int(tuning.n_trials), 0), config.HPO_MAX_TRIALS)
    if trials != tuning.n_trials:
        notes.append(
            f"tuning trials were clamped from {tuning.n_trials} to {trials} "
            f"(cap {config.HPO_MAX_TRIALS})"
        )
        tuning = tuning.model_copy(update={"n_trials": trials})

    normalized = plan.model_copy(
        update={
            "preprocessing": steps,
            "feature_engineering": features,
            "tuning": tuning,
            "iteration": iteration,
        }
    )
    return normalized, unsupported, notes


def _valid_params(
    category: str, name: str, params: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """The parameters that are valid for ``name``, plus one problem per dropped one."""
    spec = registry.get_component(category, name)  # type: ignore[arg-type]
    kept: dict[str, Any] = {}
    problems: list[str] = []
    for key, value in params.items():
        rule = spec.params.get(key)
        if rule is None:
            problems.append(f"'{key}' is not a {name} parameter")
            continue
        problem = rule.check(key, value)
        if problem is not None:
            problems.append(problem)
            continue
        kept[key] = value
    return kept, problems


def _record(
    iteration: int, requested: str, category: str, *, alternative: str | None
) -> UnsupportedRecommendation:
    return UnsupportedRecommendation(
        iteration=iteration,
        requested=requested,
        category=category,
        source="planner",
        reason="not_in_registry",
        alternative_used=alternative,
    )


def _restrict(
    plan: PlanSpec, previous: PlanSpec, weakest_block: WeakestBlock
) -> tuple[PlanSpec, str]:
    """Keep only the reflected block; copy every other block from ``previous``."""
    fields = _RESTORED[weakest_block]
    restored = plan.model_copy(update={field: getattr(previous, field) for field in fields})
    return restored, (
        f"only the '{weakest_block}' block may change on a refinement, so "
        f"{', '.join(fields)} were kept from the previous plan"
    )


def _evidence(
    plan: PlanSpec, passages: Sequence[Mapping[str, Any]]
) -> tuple[PlanSpec, str | None]:
    available = {
        str(item.get("id"))
        for item in passages
        if isinstance(item, Mapping) and item.get("id")
    }
    kept: list[str] = []
    for evidence_id in plan.evidence_ids:
        if evidence_id in available and evidence_id not in kept:
            kept.append(evidence_id)
    dropped = [value for value in plan.evidence_ids if value not in available]
    if not dropped and len(kept) == len(plan.evidence_ids):
        return plan, None
    return plan.model_copy(update={"evidence_ids": kept}), (
        f"dropped {len(dropped)} evidence id(s) that were not retrieved"
    )
