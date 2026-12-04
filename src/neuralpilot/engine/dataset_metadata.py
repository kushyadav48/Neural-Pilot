"""The dataset metadata object handed to the four agents.

``build_dataset_metadata`` is the one place the loader, profiler, target
detector and quality analysis meet. Its output is JSON-serialisable and contains
counts, column summaries, findings and assumptions — never a dataset row — so it
is safe to send to an LLM. ``DatasetMetadata.agent_payload`` is the exact shape
the Requirement Understanding, Planning, Reflection and Decision agents read.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .data_quality import DataQualityReport, analyze_quality
from .loader import LoadedDataset
from .profiling import (
    ColumnProfile,
    DatasetProfile,
    dataset_meta_features,
    profile_dataset,
)
from .target_detection import TargetDetection, detect_target_candidates

__all__ = ["DatasetMetadata", "MetaFeaturesBlock", "build_dataset_metadata"]


class MetaFeaturesBlock(BaseModel):
    """The reference representation.

    ``vector`` is ``[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]``.
    ``n_classes`` is the confirmed target's cardinality, or the preliminary
    candidate's while the target is undecided, and 0 when neither exists.
    """

    n_rows: int
    n_cols: int
    n_classes: int
    missing_pct: float
    categorical_ratio: float
    vector: list[float]


class DatasetMetadata(BaseModel):
    """Structured dataset intelligence for the agent layer."""

    schema_version: int = 1
    name: str
    fingerprint: str
    encoding: str
    delimiter: str
    n_rows: int
    n_cols: int
    meta_features: MetaFeaturesBlock
    columns: list[ColumnProfile]
    numerical_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    identifier_columns: list[str]
    free_text_columns: list[str]
    constant_columns: list[str]
    high_cardinality_columns: list[str]
    target: TargetDetection
    quality: DataQualityReport
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def agent_payload(self) -> dict[str, Any]:
        """JSON-safe view for the agents. Contains no raw dataset values."""
        return self.model_dump(mode="json")


def build_dataset_metadata(
    loaded: LoadedDataset,
    *,
    objective: str = "",
    target_column: str | None = None,
) -> DatasetMetadata:
    """Profile a loaded dataset and assemble the agent-facing metadata.

    ``target_column`` is only for a user-confirmed target. Without one, the
    preliminary detector's top candidate is used *for the quality checks only*
    and the metadata records that assumption — the final decision belongs to the
    Requirement Understanding Agent.
    """
    frame = loaded.frame
    profile = profile_dataset(frame, target_column=target_column)
    detection = detect_target_candidates(profile, objective=objective)

    assessment_target = target_column or detection.primary_candidate
    quality = analyze_quality(frame, profile, target_column=assessment_target)
    n_classes = _n_classes(profile, detection, target_column, assessment_target)

    assumptions = list(loaded.assumptions)
    if target_column is None and assessment_target is not None:
        assumptions.append(
            "quality checks used the preliminary target "
            f"'{assessment_target}'; the final target is decided by the "
            "Requirement Understanding Agent"
        )

    warnings = list(loaded.warnings)
    if profile.n_rows < 50:
        warnings.append("dataset is small; measured metrics will be noisy")
    if profile.n_cols > profile.n_rows / 10:
        warnings.append(
            f"{profile.n_cols} columns for {profile.n_rows} rows; feature count is high"
        )
    if not detection.candidates:
        warnings.append("no plausible target column was detected")

    return DatasetMetadata(
        name=loaded.name,
        fingerprint=loaded.fingerprint,
        encoding=loaded.encoding,
        delimiter=loaded.delimiter,
        n_rows=profile.n_rows,
        n_cols=profile.n_cols,
        meta_features=MetaFeaturesBlock(
            **            dataset_meta_features(
                profile.n_rows,
                profile.n_cols,
                n_classes,
                profile.missing_pct,
                profile.categorical_ratio,
            )
        ),
        columns=profile.columns,
        numerical_columns=profile.numerical_columns,
        categorical_columns=profile.categorical_columns,
        datetime_columns=profile.datetime_columns,
        identifier_columns=profile.identifier_columns,
        free_text_columns=profile.free_text_columns,
        constant_columns=profile.constant_columns,
        high_cardinality_columns=profile.high_cardinality_columns,
        target=detection,
        quality=quality,
        assumptions=assumptions,
        warnings=warnings,
    )


def _n_classes(
    profile: DatasetProfile,
    detection: TargetDetection,
    target_column: str | None,
    assessment_target: str | None,
) -> int:
    if assessment_target is None:
        return 0
    if target_column is not None:
        return int(profile.target_cardinality or 0)
    return next(
        (
            candidate.cardinality
            for candidate in detection.candidates
            if candidate.column == assessment_target
        ),
        0,
    )
