"""Requirement Understanding Agent (§3.1, §4.1, Phase 6).

It reads a natural-language prediction goal and the dataset's column summary
and produces `RequirementSpec`: the target column, the task type, the objective
weights and their confidences.

Every value the agent returns is checked here, deterministically, before the run
uses it:

- a target column that is not in the dataset sets `target_confidence` to 0.0;
- a classification target with more than `TARGET_MAX_CLASSES` values, or a
  regression target flagged categorical, switches the task type and records why;
- weights that are not clear (`weight_confidence < 0.7`) are replaced with
  `config.DEFAULT_CONSTRAINT_WEIGHTS` and the assumption is recorded;
  weights are always normalized so they sum to one;
- a `primary_metric` that does not fit the task type is dropped;
- `time_column` / `group_column` are dropped when the dataset lacks them.

Clarification rule: when `target_confidence < 0.7` the result carries exactly
one clarifying question, built from the dataset's own column names. A low weight
confidence never asks a question. Only one clarification is permitted per run;
the graph enforces that when it relays the question.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .. import config
from ..llm_langchain import StructuredCaller, call_structured
from ..schemas import ConstraintWeights, PrimaryMetric, ProblemType, RequirementSpec
from . import _view

__all__ = [
    "Assessment",
    "SYSTEM_PROMPT",
    "needs_clarification",
    "understand_requirement",
]

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the Requirement Understanding Agent of Neural Pilot.\n"
    "You read a plain-English prediction goal and the column summary of a user's CSV dataset.\n"
    "Decide which column the user wants to predict (target_column), whether the task is\n"
    "classification or regression (problem_type), and what the user values\n"
    "(constraint_weights: accuracy, latency, interpretability).\n"
    "Rules:\n"
    "- target_column must be one of the dataset's column names, copied exactly.\n"
    "- target_confidence and weight_confidence are honest values in [0, 1]; never claim\n"
    "  certainty you do not have.\n"
    "- Use the default weights (accuracy 0.7, latency 0.15, interpretability 0.15) only when\n"
    "  the goal does not reveal what the user values.\n"
    "- primary_metric is optional; set it only when the goal names a metric.\n"
    "- time_column and group_column are optional; set them only when the goal asks for a\n"
    "  time-ordered or grouped evaluation and the column exists.\n"
    "- constraints lists measurable limits the goal states (see the schema). Leave it empty\n"
    "  when the goal states none; never invent a limit.\n"
    "- assumptions lists what you inferred; keep each entry to one sentence.\n"
    "You never see raw data rows and never write code.\n"
    "Reply with one JSON object matching the RequirementSpec schema."
)

_CLASSIFICATION_METRICS: tuple[PrimaryMetric, ...] = (
    "accuracy",
    "balanced_accuracy",
    "f1_weighted",
    "f1_macro",
    "roc_auc",
)
_REGRESSION_METRICS: tuple[PrimaryMetric, ...] = ("r2", "rmse", "mae")
_QUESTION_COLUMNS = 6


@dataclass(frozen=True)
class Assessment:
    """The checked requirement plus the one question a run may ask.

    ``clarifying_question`` is None unless target confidence is below the
    threshold; the caller relays it at most once per run.
    """

    spec: RequirementSpec
    clarifying_question: str | None = None
    notes: list[str] = field(default_factory=list)


def understand_requirement(
    goal: str,
    meta_features: Any,
    *,
    llm: StructuredCaller | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Assessment:
    """Turn ``goal`` and the dataset summary into a checked RequirementSpec."""
    caller = llm or call_structured
    data = _view.meta_dict(meta_features)
    prompt = "\n\n".join(
        [
            f"Prediction goal:\n{goal.strip() or '(no goal text was given)'}",
            _view.json_block("Dataset column summary (no raw rows):", _summary(data)),
            "Return one RequirementSpec JSON object.",
        ]
    )
    reply = caller(
        prompt,
        RequirementSpec,
        system=SYSTEM_PROMPT,
        metadata={"agent": "requirement", **dict(metadata or {})},
    )
    return _guard(reply, data)


def needs_clarification(result: Assessment) -> bool:
    """Whether the run must ask the user one clarifying question."""
    return result.clarifying_question is not None


# --- Deterministic guards ---------------------------------------------------------


def _summary(data: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "n_rows",
        "n_cols",
        "n_classes",
        "missing_pct",
        "categorical_ratio",
        "text_ratio",
        "datetime_present",
        "max_cardinality",
        "minority_class_ratio",
        "target_skew",
        "columns",
    )
    return {key: data[key] for key in keys if key in data}


def _guard(spec: RequirementSpec, data: Mapping[str, Any]) -> Assessment:
    names = _view.column_names(data)
    target = _view.column(data, spec.target_column)
    notes = list(spec.assumptions)
    confidence = float(spec.target_confidence)

    if target is None:
        confidence = 0.0
        notes.append(
            f"target column '{spec.target_column}' is not a column in the dataset"
        )

    problem_type = spec.problem_type
    if target is not None:
        n_unique = int(target.get("n_unique") or 0)
        if problem_type == "classification" and n_unique > config.TARGET_MAX_CLASSES:
            problem_type = "regression"
            notes.append(
                f"classification needs at most {config.TARGET_MAX_CLASSES} classes but "
                f"'{spec.target_column}' has {n_unique}, so regression is used"
            )
        elif problem_type == "regression" and target.get("is_categorical"):
            problem_type = "classification"
            notes.append(
                f"'{spec.target_column}' is categorical, so classification is used"
            )

    weights = spec.constraint_weights
    if float(spec.weight_confidence) < config.WEIGHT_CONFIDENCE_THRESHOLD:
        weights = ConstraintWeights(**config.DEFAULT_CONSTRAINT_WEIGHTS)
        notes.append(
            "the objective weights were not clear, so the default weights "
            "(accuracy 0.7, latency 0.15, interpretability 0.15) are used"
        )

    primary = _primary_metric(spec.primary_metric, problem_type, notes)
    time_column = _optional_column(spec.time_column, names, "time", notes)
    group_column = _optional_column(spec.group_column, names, "group", notes)

    guarded = spec.model_copy(
        update={
            "target_confidence": confidence,
            "problem_type": problem_type,
            "constraint_weights": weights.normalized(),
            "primary_metric": primary,
            "time_column": time_column,
            "group_column": group_column,
            "assumptions": _unique(notes),
        }
    )
    question = None
    if confidence < config.TARGET_CONFIDENCE_THRESHOLD:
        question = _question(
            spec.target_column if target is None else None,
            names,
        )
        logger.info(
            "target confidence %.2f is below %.2f; one clarification is queued",
            confidence,
            config.TARGET_CONFIDENCE_THRESHOLD,
        )
    return Assessment(spec=guarded, clarifying_question=question, notes=guarded.assumptions)


def _primary_metric(
    primary: PrimaryMetric | None, problem_type: ProblemType, notes: list[str]
) -> PrimaryMetric | None:
    if primary is None:
        return None
    allowed = _REGRESSION_METRICS if problem_type == "regression" else _CLASSIFICATION_METRICS
    if primary in allowed:
        return primary
    notes.append(
        f"primary metric '{primary}' does not fit {problem_type}, so the engine's "
        "deterministic default is used"
    )
    return None


def _optional_column(
    name: str | None, names: list[str], kind: str, notes: list[str]
) -> str | None:
    if name is None:
        return None
    if name in names:
        return name
    notes.append(f"{kind} column '{name}' is not in the dataset and was ignored")
    return None


def _question(invalid: str | None, names: list[str]) -> str:
    """The single question a run may ask, built from the dataset's columns."""
    lead = (
        f"'{invalid}' is not a column in this dataset."
        if invalid
        else "I could not tell which column you want to predict."
    )
    candidates = ", ".join(f"'{name}'" for name in names[:_QUESTION_COLUMNS])
    listing = candidates or "the dataset has no usable columns"
    return f"{lead} Which column should be predicted? The columns start with: {listing}."


def _unique(notes: list[str]) -> list[str]:
    seen: set[str] = set()
    unique = []
    for note in notes:
        text = str(note).strip()
        if text and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique
