"""Reflection Agent (§3.3, §4.3, Phase 6).

It reads the measured `ValidationReport` (and, when available, the execution
diagnostics), names the one weakest pipeline block, explains why it is
underperforming and proposes at most three concrete changes.

A deterministic guard then checks its reply before the decision step sees it:

- a suggestion that targets any block other than the weakest one is dropped;
- a suggestion naming the configuration the plan already uses is dropped;
- a tuner suggestion is dropped when the plan does not tune (``NoTuning``);
- a component that is not registered is dropped;
- identical suggestions are kept once;
- ``violated_constraints`` keeps only the constraints the report marks failing;
- when no suggestion survives, ``proposed_action`` becomes ``none`` so the
  decision step cannot refine on an untried-looking change that is already tried;
- when a suggestion survives but no action is named, the block's change action is
  used so the proposal is never silently dropped.

The guard's removals are recorded in `guard_notes`; nothing is removed
silently.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from .. import registry
from ..llm_langchain import StructuredCaller, call_structured
from ..schemas import (
    AttemptSummary,
    ExecutionResult,
    PlanSpec,
    ReflectionOutput,
    ReflectionSuggestion,
    ValidationReport,
)
from . import _view

__all__ = ["SYSTEM_PROMPT", "guard_reflection", "reflect"]

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the Reflection Agent of Neural Pilot.\n"
    "You diagnose the weakest pipeline block from a measured validation report and\n"
    "explain how the next iteration should improve it.\n"
    "Rules:\n"
    "- weakest_block is exactly one of preprocessing, feature_engineering,\n"
    "  model_family, hyperparameters.\n"
    "- rationale explains why that block is the weakest, citing the reported metrics,\n"
    "  per-block durations or constraint results.\n"
    "- diagnosis names the failure mode in one or two sentences.\n"
    "- suggestions name only registry components; each carries a one-sentence\n"
    "  rationale, and there are at most three.\n"
    "- violated_constraints may only list constraints the report marks as failing.\n"
    "- proposed_action is the single change the next planning step should make.\n"
    "- confidence is your honest value in [0, 1].\n"
    "You never write or execute code and never see raw data rows.\n"
    "Reply with one JSON object matching the ReflectionOutput schema."
)

_BLOCK_CATEGORIES: dict[str, tuple[str, ...]] = {
    "preprocessing": ("encoder", "scaler"),
    "feature_engineering": ("feature_engineering",),
    "model_family": ("model_family",),
    "hyperparameters": ("tuner",),
}
_DEFAULT_ACTIONS: dict[str, str] = {
    "preprocessing": "change_preprocessing",
    "feature_engineering": "change_feature_engineering",
    "model_family": "change_model",
    "hyperparameters": "expand_search",
}
_TOP_ATTEMPTS = 5


def reflect(
    plan: PlanSpec,
    validation: ValidationReport,
    *,
    execution: ExecutionResult | None = None,
    previous_attempts: Sequence[AttemptSummary] = (),
    iteration: int = 0,
    llm: StructuredCaller | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ReflectionOutput:
    """Analyse ``validation`` and return a checked ReflectionOutput."""
    caller = llm or call_structured
    prompt = _prompt(
        plan,
        validation,
        execution=execution,
        previous_attempts=previous_attempts,
        iteration=iteration,
    )
    reply = caller(
        prompt,
        ReflectionOutput,
        system=SYSTEM_PROMPT,
        metadata={"agent": "reflection", "iteration": iteration, **dict(metadata or {})},
    )
    return guard_reflection(reply, plan=plan, validation=validation)


# --- Prompt -----------------------------------------------------------------------


def _prompt(
    plan: PlanSpec,
    validation: ValidationReport,
    *,
    execution: ExecutionResult | None,
    previous_attempts: Sequence[AttemptSummary],
    iteration: int,
) -> str:
    sections = [
        f"This is iteration {iteration}.",
        _view.json_block(
            "Plan that produced this attempt:",
            plan.model_dump(mode="json"),
        ),
        _view.json_block(
            "Measured validation report:",
            validation.model_dump(mode="json"),
        ),
        _registry_section(),
        _view.json_block(
            "Attempts measured so far (do not propose one already tried):",
            [_attempt(item) for item in previous_attempts[-_TOP_ATTEMPTS:]],
        ),
    ]
    if execution is not None:
        sections.insert(
            4,
            _view.json_block(
                "Execution diagnostics:",
                {
                    "diagnostics": [
                        item.model_dump(mode="json") for item in execution.diagnostics
                    ],
                    "fallbacks": list(execution.fallbacks),
                    "plan_adjustments": list(execution.plan_adjustments),
                },
            ),
        )
    sections.append("Return one ReflectionOutput JSON object.")
    return "\n\n".join(sections)


def _registry_section() -> str:
    lines = ["Registry names a suggestion may use:"]
    for category in ("encoder", "scaler", "feature_engineering", "model_family", "tuner"):
        lines.append(f"- {category}: {', '.join(registry.component_names(category))}")
    return "\n".join(lines)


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
        "feasible": item.feasible,
    }


# --- Deterministic guard ----------------------------------------------------------


def guard_reflection(
    reflection: ReflectionOutput,
    *,
    plan: PlanSpec,
    validation: ValidationReport,
) -> ReflectionOutput:
    """Strip proposals that cannot change anything, and note each removal."""
    notes = list(reflection.guard_notes)
    categories = _BLOCK_CATEGORIES[reflection.weakest_block]
    kept: list[ReflectionSuggestion] = []
    seen: set[tuple[str, str]] = set()

    for suggestion in reflection.suggestions:
        key = (suggestion.category, suggestion.component)
        if key in seen:
            continue
        reason = _drop_reason(suggestion, plan, categories)
        if reason is None:
            kept.append(suggestion)
            seen.add(key)
        else:
            notes.append(
                f"dropped {suggestion.category} suggestion "
                f"'{suggestion.component}': {reason}"
            )

    action = reflection.proposed_action
    if action != "none" and not kept:
        notes.append(
            f"no suggestion can change the weakest block, so the proposed "
            f"'{action}' action was dropped"
        )
        action = "none"
    elif action == "none" and kept:
        action = _DEFAULT_ACTIONS[reflection.weakest_block]  # type: ignore[assignment]
        notes.append(f"proposed action set to '{action}' for the surviving suggestions")

    violated, constraint_notes = _violated(reflection.violated_constraints, validation)
    notes.extend(constraint_notes)
    return reflection.model_copy(
        update={
            "suggestions": kept,
            "proposed_action": action,
            "violated_constraints": violated,
            "guard_notes": notes,
        }
    )


def _drop_reason(
    suggestion: ReflectionSuggestion,
    plan: PlanSpec,
    categories: tuple[str, ...],
) -> str | None:
    if suggestion.category not in categories:
        return f"it changes {suggestion.category}, not the weakest block"
    if suggestion.category == "model_family" and suggestion.component == plan.model_family:
        return "the plan already uses this model family"
    if suggestion.category == "tuner" and plan.tuning.component == "NoTuning":
        return "the plan does not tune (NoTuning)"
    if not registry.is_registered(suggestion.category, suggestion.component):  # type: ignore[arg-type]
        return f"'{suggestion.component}' is not registered as {suggestion.category}"
    return None


def _violated(
    names: Sequence[str], validation: ValidationReport
) -> tuple[list[str], list[str]]:
    failed = {result.name for result in validation.constraint_results if not result.passed}
    kept = [name for name in names if name in failed]
    notes = [
        f"dropped constraint '{name}': the validation report does not show it failing"
        for name in names
        if name not in failed
    ]
    return kept, notes
