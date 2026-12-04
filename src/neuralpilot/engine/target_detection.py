"""Preliminary target-column ranking.

This is deliberately not a decision. It ranks plausible target columns from
three deterministic signals — the column name, the user's plain-English
objective, and the column's data shape — so the Requirement Understanding Agent
has a short, justified list when it makes the real choice. The top candidate and
``is_confident`` are hints only; nothing downstream may treat them as final.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .. import config
from ..schemas import ProblemType
from .profiling import ColumnProfile, DatasetProfile

__all__ = ["TargetCandidate", "TargetDetection", "detect_target_candidates"]

# Signals, largest first. The score is capped at 1.0.
_NAME_HINT_SCORE = 0.5
_OBJECTIVE_SCORE = 0.35
_CLASSIFICATION_SHAPE_SCORE = 0.15
_BINARY_BONUS = 0.05
_REGRESSION_SHAPE_SCORE = 0.15
_MISSING_PENALTY_MILD = 0.1
_MISSING_PENALTY_HEAVY = 0.2

# Column names that usually denote the label.
_NAME_HINTS = frozenset(
    {
        "target",
        "label",
        "labels",
        "class",
        "outcome",
        "result",
        "response",
        "y",
        "churn",
        "survived",
        "survival",
        "fraud",
        "default",
        "purchased",
        "converted",
        "clicked",
        "price",
        "salary",
        "revenue",
        "sales",
        "score",
        "rating",
        "quality",
        "diagnosis",
        "species",
        "sentiment",
        "spam",
        "amount",
        "cost",
        "profit",
        "demand",
        "temperature",
        "mpg",
        "readmitted",
        "attrition",
        "approved",
    }
)
_NAME_SUFFIXES = ("_label", "_target", "_class", "_outcome", "_flag", "_value")
_NAME_PREFIXES = ("is_", "has_")
# Words that say nothing about which column is the label.
_OBJECTIVE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "best",
        "build",
        "by",
        "can",
        "column",
        "data",
        "dataset",
        "for",
        "from",
        "given",
        "in",
        "is",
        "it",
        "model",
        "of",
        "on",
        "predict",
        "predicting",
        "prediction",
        "should",
        "target",
        "that",
        "the",
        "this",
        "to",
        "using",
        "we",
        "which",
        "with",
    }
)
_WORD = re.compile(r"[a-z0-9]+")
_UNSUITABLE_KINDS = frozenset({"identifier", "text", "datetime", "constant"})


class TargetCandidate(BaseModel):
    """One plausible target, with the evidence behind its score."""

    column: str
    score: float = Field(ge=0.0, le=1.0)
    problem_type_hint: ProblemType | None = None
    cardinality: int
    missing_pct: float
    reasons: list[str] = Field(default_factory=list)


class TargetDetection(BaseModel):
    """Ranked candidates. Preliminary analysis, not a decision."""

    objective: str = ""
    candidates: list[TargetCandidate] = Field(default_factory=list)
    primary_candidate: str | None = None
    is_confident: bool = False
    notes: list[str] = Field(default_factory=list)


def detect_target_candidates(
    profile: DatasetProfile, *, objective: str = ""
) -> TargetDetection:
    """Rank target candidates using names, types/cardinality and the objective."""
    objective_tokens = _tokens(objective)
    candidates: list[TargetCandidate] = []

    for column in profile.columns:
        candidate = _score_column(column, profile.n_rows, objective_tokens)
        if candidate is not None:
            candidates.append(candidate)

    candidates.sort(key=lambda candidate: (-candidate.score, candidate.column))
    primary = candidates[0].column if candidates else None
    margin = (
        candidates[0].score - candidates[1].score if len(candidates) > 1 else 1.0
    )
    is_confident = bool(
        candidates
        and candidates[0].score >= config.TARGET_CONFIDENCE_THRESHOLD
        and margin >= config.TARGET_CONFIDENCE_MARGIN
    )

    notes = ["preliminary ranking only; the Requirement Understanding Agent decides the target"]
    if not candidates:
        notes.append("no column is usable as a target")
    return TargetDetection(
        objective=objective,
        candidates=candidates,
        primary_candidate=primary,
        is_confident=is_confident,
        notes=notes,
    )


def _score_column(
    column: ColumnProfile, n_rows: int, objective_tokens: set[str]
) -> TargetCandidate | None:
    if column.kind in _UNSUITABLE_KINDS:
        return None
    if column.n_unique < 2:
        return None

    score = 0.0
    reasons: list[str] = []

    name_reason = _name_signal(column.name)
    if name_reason is not None:
        score += _NAME_HINT_SCORE
        reasons.append(name_reason)

    objective_score = _objective_signal(column.name, objective_tokens)
    if objective_score > 0:
        score += _OBJECTIVE_SCORE * objective_score
        reasons.append("column name appears in the objective")

    problem_type: ProblemType | None = None
    if 2 <= column.n_unique <= config.TARGET_MAX_CLASSES:
        problem_type = "classification"
        score += _CLASSIFICATION_SHAPE_SCORE
        reasons.append(f"{column.n_unique} distinct values fit classification")
        if column.n_unique == 2:
            score += _BINARY_BONUS
    elif column.is_numeric:
        problem_type = "regression"
        score += _REGRESSION_SHAPE_SCORE
        reasons.append("continuous numeric column fits regression")

    if column.missing_pct >= 50.0:
        score -= _MISSING_PENALTY_HEAVY
        reasons.append(f"{column.missing_pct:.1f}% of values are missing")
    elif column.missing_pct >= 20.0:
        score -= _MISSING_PENALTY_MILD
        reasons.append(f"{column.missing_pct:.1f}% of values are missing")

    score = round(min(max(score, 0.0), 1.0), 4)
    if score <= 0.0:
        return None
    return TargetCandidate(
        column=column.name,
        score=score,
        problem_type_hint=problem_type,
        cardinality=column.n_unique,
        missing_pct=float(column.missing_pct),
        reasons=reasons,
    )


def _name_signal(name: str) -> str | None:
    normalized = _normalize(name)
    if normalized in _NAME_HINTS:
        return f"name '{name}' is a common target name"
    if normalized.endswith(_NAME_SUFFIXES):
        return f"name '{name}' ends with a label suffix"
    if normalized.startswith(_NAME_PREFIXES):
        return f"name '{name}' reads as a boolean indicator"
    return None


def _objective_signal(name: str, objective_tokens: set[str]) -> float:
    """Share of the column's own name words that the objective mentions."""
    if not objective_tokens:
        return 0.0
    name_tokens = [
        token
        for token in _tokens(_normalize(name))
        if token not in _OBJECTIVE_STOPWORDS
    ]
    if not name_tokens:
        return 0.0
    matched = sum(token in objective_tokens for token in name_tokens)
    return matched / len(name_tokens)


def _normalize(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))
