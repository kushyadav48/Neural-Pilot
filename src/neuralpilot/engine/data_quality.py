"""Data-quality findings for an uploaded dataset.

Every check is deterministic and bounded: leakage searches run on a fixed
sample (``config.LEAKAGE_SAMPLE_ROWS``, seeded by ``config.SEED``) so a very
large dataset cannot make the analysis slow or its result unstable. The report
records assumptions and warnings for the agents; it never includes raw rows.
"""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from .. import config
from ..errors import InvalidTargetError
from .profiling import DatasetProfile

__all__ = [
    "DataQualityReport",
    "LeakageSuspect",
    "MissingColumn",
    "QualityIssue",
    "analyze_quality",
]

Severity = Literal["info", "warning", "error"]
_MISSING_SENTINEL = "<missing>"
_MIN_TOKEN_LENGTH = 3


class QualityIssue(BaseModel):
    code: str
    severity: Severity
    message: str
    columns: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class MissingColumn(BaseModel):
    column: str
    n_missing: int
    missing_pct: float


class LeakageSuspect(BaseModel):
    column: str
    reason: Literal[
        "duplicate_of_target",
        "name_overlap",
        "perfect_separation",
        "near_perfect_correlation",
    ]
    score: float = Field(ge=0.0, le=1.0)
    message: str


class DataQualityReport(BaseModel):
    issues: list[QualityIssue] = Field(default_factory=list)
    n_duplicate_rows: int = 0
    duplicate_pct: float = 0.0
    missing_columns: list[MissingColumn] = Field(default_factory=list)
    target_column: str | None = None
    class_distribution: dict[str, int] = Field(default_factory=dict)
    class_imbalance_ratio: float | None = None
    minority_class_ratio: float | None = None
    potential_identifiers: list[str] = Field(default_factory=list)
    high_cardinality_columns: list[str] = Field(default_factory=list)
    leakage_suspects: list[LeakageSuspect] = Field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        return [issue.message for issue in self.issues if issue.severity != "info"]


def analyze_quality(
    frame: pd.DataFrame,
    profile: DatasetProfile,
    *,
    target_column: str | None = None,
) -> DataQualityReport:
    """Measure missingness, duplicates, imbalance, identifiers and leakage."""
    if target_column is not None and target_column not in frame.columns:
        raise InvalidTargetError(
            f"target column '{target_column}' is not in the dataset",
            details={"target": target_column},
        )

    issues: list[QualityIssue] = []
    missing_columns = [
        MissingColumn(
            column=column.name,
            n_missing=column.n_missing,
            missing_pct=column.missing_pct,
        )
        for column in profile.columns
        if column.n_missing > 0
    ]

    if missing_columns:
        severe = [
            column
            for column in missing_columns
            if column.missing_pct >= config.MISSING_COLUMN_WARN_PCT
        ]
        severe_note = (
            f"; {len(severe)} above {config.MISSING_COLUMN_WARN_PCT:g}%" if severe else ""
        )
        issues.append(
            QualityIssue(
                code="missing_values",
                severity="warning" if severe else "info",
                message=(
                    f"{len(missing_columns)} column(s) have missing values{severe_note}"
                ),
                columns=[column.column for column in (severe or missing_columns)],
                details={"overall_missing_pct": profile.missing_pct},
            )
        )

    n_duplicate_rows = int(frame.duplicated().sum())
    duplicate_pct = 100.0 * n_duplicate_rows / profile.n_rows if profile.n_rows else 0.0
    if n_duplicate_rows:
        issues.append(
            QualityIssue(
                code="duplicate_rows",
                severity="warning" if duplicate_pct >= config.DUPLICATE_WARN_PCT else "info",
                message=f"{n_duplicate_rows} duplicate row(s) ({duplicate_pct:.1f}%)",
                details={"rows": n_duplicate_rows, "pct": duplicate_pct},
            )
        )

    identifiers = [
        column for column in profile.identifier_columns if column != target_column
    ]
    if identifiers:
        issues.append(
            QualityIssue(
                code="potential_identifiers",
                severity="warning",
                message=f"{len(identifiers)} column(s) look like identifiers",
                columns=identifiers,
                details={"unique_ratio_threshold": config.ID_UNIQUE_RATIO},
            )
        )

    high_cardinality = [
        column for column in profile.high_cardinality_columns if column != target_column
    ]
    if high_cardinality:
        issues.append(
            QualityIssue(
                code="high_cardinality_categorical",
                severity="warning",
                message=f"{len(high_cardinality)} categorical column(s) have high cardinality",
                columns=high_cardinality,
                details={"min_unique": config.HIGH_CARDINALITY_MIN_UNIQUE},
            )
        )

    class_distribution: dict[str, int] = {}
    imbalance_ratio: float | None = None
    minority_ratio: float | None = None
    if target_column is not None:
        target = frame[target_column].dropna()
        n_classes = int(target.nunique())
        if (
            target_column in profile.identifier_columns
            or target_column in profile.free_text_columns
        ):
            issues.append(
                QualityIssue(
                    code="unusable_target",
                    severity="error",
                    message=f"target '{target_column}' is an identifier or free-text column",
                    columns=[target_column],
                )
            )
        if 2 <= n_classes <= config.TARGET_MAX_CLASSES:
            counts = target.value_counts()
            class_distribution = {str(label): int(count) for label, count in counts.items()}
            imbalance_ratio = float(counts.max() / counts.min())
            minority_ratio = float(counts.min() / counts.sum())
            if (
                imbalance_ratio >= config.CLASS_IMBALANCE_WARN_RATIO
                or minority_ratio < config.IMBALANCE_MINORITY_SHARE
            ):
                issues.append(
                    QualityIssue(
                        code="class_imbalance",
                        severity="warning",
                        message=(
                            f"classes are imbalanced ({imbalance_ratio:.1f}:1, "
                            f"minority {minority_ratio:.1%})"
                        ),
                        columns=[target_column],
                        details={
                            "imbalance_ratio": imbalance_ratio,
                            "minority_ratio": minority_ratio,
                        },
                    )
                )
        target_profile = next(
            (column for column in profile.columns if column.name == target_column), None
        )
        if target_profile is not None and target_profile.n_missing:
            issues.append(
                QualityIssue(
                    code="missing_target",
                    severity=(
                        "error"
                        if target_profile.missing_pct >= config.TARGET_MISSING_BLOCK_PCT
                        else "warning"
                    ),
                    message=(
                        f"target '{target_column}' has "
                        f"{target_profile.missing_pct:.1f}% missing values"
                    ),
                    columns=[target_column],
                )
            )

    suspects = _leakage_suspects(frame, profile, target_column)
    if suspects:
        issues.append(
            QualityIssue(
                code="target_leakage",
                severity="warning",
                message=f"{len(suspects)} column(s) may leak the target",
                columns=[suspect.column for suspect in suspects],
                details={"reasons": [suspect.reason for suspect in suspects]},
            )
        )

    return DataQualityReport(
        issues=issues,
        n_duplicate_rows=n_duplicate_rows,
        duplicate_pct=float(duplicate_pct),
        missing_columns=missing_columns,
        target_column=target_column,
        class_distribution=class_distribution,
        class_imbalance_ratio=imbalance_ratio,
        minority_class_ratio=minority_ratio,
        potential_identifiers=identifiers,
        high_cardinality_columns=high_cardinality,
        leakage_suspects=suspects,
    )


# --- Leakage -------------------------------------------------------------------


def _leakage_suspects(
    frame: pd.DataFrame, profile: DatasetProfile, target_column: str | None
) -> list[LeakageSuspect]:
    if target_column is None or target_column not in frame.columns:
        return []
    target = frame[target_column]
    if int(target.nunique(dropna=True)) < 2:
        return []

    sample = frame
    if len(frame) > config.LEAKAGE_SAMPLE_ROWS:
        sample = frame.sample(n=config.LEAKAGE_SAMPLE_ROWS, random_state=config.SEED)
    sample_target = sample[target_column]

    suspects: list[LeakageSuspect] = []
    for column in profile.column_names:
        if column == target_column:
            continue
        series = sample[column]

        if _same_values(series, sample_target):
            suspects.append(
                LeakageSuspect(
                    column=column,
                    reason="duplicate_of_target",
                    score=1.0,
                    message=f"'{column}' repeats the target's values",
                )
            )
            continue

        if _name_overlap(column, target_column):
            suspects.append(
                LeakageSuspect(
                    column=column,
                    reason="name_overlap",
                    score=0.8,
                    message=f"'{column}' shares a name with the target",
                )
            )
            continue

        purity = _perfect_separation(sample, column, target_column)
        if purity is not None:
            suspects.append(
                LeakageSuspect(
                    column=column,
                    reason="perfect_separation",
                    score=round(purity, 4),
                    message=f"each '{column}' value maps to one target class",
                )
            )
            continue

        correlation = _near_perfect_correlation(sample, column, target_column)
        if correlation is not None:
            suspects.append(
                LeakageSuspect(
                    column=column,
                    reason="near_perfect_correlation",
                    score=round(correlation, 4),
                    message=f"'{column}' is almost perfectly correlated with the target",
                )
            )
    return suspects


def _same_values(left: pd.Series, right: pd.Series) -> bool:
    return bool(
        left.astype("string").fillna(_MISSING_SENTINEL).equals(
            right.astype("string").fillna(_MISSING_SENTINEL)
        )
    )


def _name_overlap(column: str, target: str) -> bool:
    left = _normalize_name(column)
    right = _normalize_name(target)
    if left == right or len(left) < _MIN_TOKEN_LENGTH or len(right) < _MIN_TOKEN_LENGTH:
        return False
    left_tokens = left.split("_")
    right_tokens = right.split("_")
    if set(left_tokens) <= set(right_tokens) or set(right_tokens) <= set(left_tokens):
        return True
    meaningful = {
        token for token in left_tokens if len(token) >= _MIN_TOKEN_LENGTH
    } & {token for token in right_tokens if len(token) >= _MIN_TOKEN_LENGTH}
    return len(meaningful) >= 2


def _normalize_name(name: str) -> str:
    return "_".join(part for part in name.strip().lower().replace("-", "_").split("_") if part)


def _perfect_separation(
    sample: pd.DataFrame, column: str, target_column: str
) -> float | None:
    if sample[column].nunique(dropna=True) > config.TARGET_MAX_CLASSES:
        return None
    if sample[target_column].nunique(dropna=True) > config.TARGET_MAX_CLASSES:
        return None
    counts = sample.groupby([column, target_column], dropna=True, observed=True).size()
    if counts.empty:
        return None
    totals = counts.groupby(level=0).sum()
    purity = float((counts.groupby(level=0).max() / totals).max())
    return purity if purity >= config.LEAKAGE_SCORE_THRESHOLD else None


def _near_perfect_correlation(
    sample: pd.DataFrame, column: str, target_column: str
) -> float | None:
    target = sample[target_column]
    series = sample[column]
    if not (
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    ):
        return None
    if not (
        pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target)
    ):
        return None
    correlation = series.astype("float64").corr(target.astype("float64"))
    if pd.isna(correlation):
        return None
    strength = abs(float(correlation))
    return strength if strength >= config.LEAKAGE_CORRELATION_THRESHOLD else None
