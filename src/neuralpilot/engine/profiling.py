"""Deterministic column profiling and dataset meta-features.

Everything here is measured, never inferred from a model: the same DataFrame
always produces the same profile. The result is the only view of the dataset's
structure the agents ever receive, so it describes names, types, cardinality
and missing shares — never rows or cell values.

Two notions of "categorical" are reported on purpose:

- ``kind`` / ``is_categorical``: the column's structural role. A numeric column
  with 100 distinct values is ``numeric`` even if it has few values.
- ``encoded_as_categorical``: whether preprocessing must encode the column.
  This reuses ``meta_features.is_categorical_column`` (low-cardinality numeric
  columns included), so ``categorical_ratio`` — and therefore the retrieval
  vector ``[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]`` —
  matches the meta-features stored for past experiments.
"""

from __future__ import annotations

import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from .. import config
from ..errors import DatasetError, InvalidTargetError
from ..meta_features import is_categorical_column

__all__ = ["ColumnKind", "ColumnProfile", "DatasetProfile", "profile_dataset"]

ColumnKind = Literal["numeric", "categorical", "datetime", "identifier", "text", "constant"]

_IDENTIFIER_NAME = re.compile(
    r"(^|_)(id|uuid|guid|key|index|idx|pk|rowid)($|_)|^(id|uuid|guid)$", re.IGNORECASE
)
_DATETIME_HINT = re.compile(
    r"\d{4}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}:\d{2}|\d{4}-\d{2}-\d{2}T"
)


class ColumnProfile(BaseModel):
    """Structure of one column. Holds counts and flags, never values."""

    name: str
    position: int
    dtype: str
    kind: ColumnKind
    n_unique: int
    n_missing: int
    missing_pct: float
    unique_ratio: float
    is_numeric: bool
    is_categorical: bool
    is_datetime: bool
    is_identifier: bool
    is_free_text: bool
    is_constant: bool
    # Whether preprocessing has to encode the column (may be true for a
    # low-cardinality numeric column even when `is_categorical` is false).
    encoded_as_categorical: bool
    high_cardinality: bool


class DatasetProfile(BaseModel):
    """Shape, column roles and the reference meta-feature vector."""

    n_rows: int
    n_cols: int
    column_names: list[str]
    columns: list[ColumnProfile]
    missing_pct: float
    categorical_ratio: float
    numerical_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    identifier_columns: list[str]
    free_text_columns: list[str]
    constant_columns: list[str]
    high_cardinality_columns: list[str]
    target_column: str | None = None
    target_cardinality: int | None = None
    class_distribution: dict[str, int] = Field(default_factory=dict)
    # [n_rows, n_cols, n_classes, missing_pct, categorical_ratio]
    meta_features: list[float] = Field(default_factory=list)

    def column(self, name: str) -> ColumnProfile:
        for profile in self.columns:
            if profile.name == name:
                return profile
        raise KeyError(name)

    def kinds(self) -> dict[str, ColumnKind]:
        return {profile.name: profile.kind for profile in self.columns}


def profile_dataset(
    frame: pd.DataFrame, *, target_column: str | None = None
) -> DatasetProfile:
    """Profile ``frame`` without modifying it.

    ``target_column`` is optional; when given it must exist, and it is used
    only to measure cardinality, class distribution and ``n_classes``.
    """
    if frame.empty or frame.shape[1] == 0:
        raise DatasetError("cannot profile an empty dataset")
    if frame.columns.duplicated().any():
        duplicates = sorted({str(c) for c in frame.columns[frame.columns.duplicated()]})
        raise DatasetError("cannot profile duplicate column names", details={"columns": duplicates})
    if target_column is not None and target_column not in frame.columns:
        raise InvalidTargetError(
            f"target column '{target_column}' is not in the dataset",
            details={"target": target_column},
        )

    n_rows = int(len(frame))
    n_cols = int(frame.shape[1])
    columns = [
        _profile_column(str(name), position, frame[name], n_rows)
        for position, name in enumerate(frame.columns)
    ]

    missing_pct = float(frame.isna().to_numpy().mean() * 100.0)
    categorical_ratio = sum(column.encoded_as_categorical for column in columns) / n_cols

    target = frame[target_column] if target_column is not None else None
    n_classes = int(target.nunique(dropna=True)) if target is not None else 0
    class_distribution: dict[str, int] = {}
    if target is not None and 1 <= n_classes <= config.TARGET_MAX_CLASSES:
        counts = target.value_counts(dropna=True)
        class_distribution = {str(label): int(count) for label, count in counts.items()}

    by_kind = {
        kind: [column.name for column in columns if column.kind == kind]
        for kind in ("numeric", "categorical", "datetime", "identifier", "text", "constant")
    }
    high_cardinality = [
        column.name
        for column in columns
        if column.high_cardinality and column.name != target_column
    ]

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        column_names=[column.name for column in columns],
        columns=columns,
        missing_pct=missing_pct,
        categorical_ratio=float(categorical_ratio),
        numerical_columns=by_kind["numeric"],
        categorical_columns=by_kind["categorical"],
        datetime_columns=by_kind["datetime"],
        identifier_columns=by_kind["identifier"],
        free_text_columns=by_kind["text"],
        constant_columns=by_kind["constant"],
        high_cardinality_columns=high_cardinality,
        target_column=target_column,
        target_cardinality=n_classes if target is not None else None,
        class_distribution=class_distribution,
        meta_features=[
            float(n_rows),
            float(n_cols),
            float(n_classes),
            float(missing_pct),
            float(categorical_ratio),
        ],
    )


# --- Column helpers ------------------------------------------------------------


def _profile_column(name: str, position: int, series: pd.Series, n_rows: int) -> ColumnProfile:
    n_missing = int(series.isna().sum())
    n_present = n_rows - n_missing
    n_unique = int(series.nunique(dropna=True))
    missing_pct = 100.0 * n_missing / n_rows if n_rows else 0.0
    unique_ratio = n_unique / n_present if n_present else 0.0

    is_string = bool(
        pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    )
    is_bool = bool(pd.api.types.is_bool_dtype(series))
    is_numeric_dtype = bool(pd.api.types.is_numeric_dtype(series)) and not is_bool

    constant = n_unique <= 1
    datetime = bool(pd.api.types.is_datetime64_any_dtype(series)) or (
        is_string and _looks_datetime(series)
    )
    identifier = False
    if not constant and not datetime:
        identifier = _looks_identifier(
            name, series, n_unique, n_present, unique_ratio, is_string, is_numeric_dtype
        )
    free_text = bool(
        is_string
        and not (constant or datetime or identifier)
        and n_unique >= config.FREE_TEXT_MIN_UNIQUE
        and unique_ratio > config.FREE_TEXT_MIN_UNIQUE_RATIO
    )

    if constant:
        kind: ColumnKind = "constant"
    elif datetime:
        kind = "datetime"
    elif identifier:
        kind = "identifier"
    elif free_text:
        kind = "text"
    elif is_numeric_dtype:
        kind = "numeric"
    else:
        kind = "categorical"

    high_cardinality = bool(
        kind == "categorical" and n_unique >= config.HIGH_CARDINALITY_MIN_UNIQUE
    )

    return ColumnProfile(
        name=name,
        position=position,
        dtype=str(series.dtype),
        kind=kind,
        n_unique=n_unique,
        n_missing=n_missing,
        missing_pct=float(missing_pct),
        unique_ratio=float(unique_ratio),
        is_numeric=kind == "numeric",
        is_categorical=kind == "categorical",
        is_datetime=kind == "datetime",
        is_identifier=kind == "identifier",
        is_free_text=kind == "text",
        is_constant=kind == "constant",
        # Timestamps are never encoded, whether they arrive as datetime64 or as
        # strings; encoding them would also make the vector depend on the CSV
        # round-trip. Free text and identifier strings stay as the shared helper
        # classifies them, matching the meta-features of past experiments.
        encoded_as_categorical=bool(
            kind != "datetime" and is_categorical_column(series)
        ),
        high_cardinality=high_cardinality,
    )


def _looks_identifier(
    name: str,
    series: pd.Series,
    n_unique: int,
    n_present: int,
    unique_ratio: float,
    is_string: bool,
    is_numeric_dtype: bool,
) -> bool:
    if n_present == 0 or n_unique <= 1 or unique_ratio < config.ID_UNIQUE_RATIO:
        return False
    if _IDENTIFIER_NAME.search(name.strip()):
        return True
    if is_numeric_dtype and _is_sequential(series):
        return True
    if is_string:
        text = series.dropna().astype("string")
        mean_length = float(text.str.len().mean())
        spaced = float(text.str.contains(r"\s", regex=True, na=False).mean())
        return mean_length <= 40 and spaced < 0.2
    return False


def _is_sequential(series: pd.Series) -> bool:
    values = series.dropna()
    if len(values) < 10:
        return False
    numeric = pd.to_numeric(values, errors="coerce").to_numpy()
    if pd.isna(numeric).any():
        return False
    if (numeric != numeric.astype("int64")).any():
        return False
    first = int(numeric[0])
    if first not in (0, 1):
        return False
    return bool((numeric[1:] - numeric[:-1] == 1).all())


def _looks_datetime(series: pd.Series) -> bool:
    """String timestamps: a date-like sample that parses almost entirely.

    The sample is the head of the column (not a random draw), so the result is
    deterministic regardless of hashing or iteration order.
    """
    values = series.dropna()
    if len(values) < 2:
        return False
    sample = values.iloc[: config.DATETIME_SAMPLE_ROWS].astype("string")
    if not sample.str.contains(_DATETIME_HINT, regex=True, na=False).any():
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= config.DATETIME_PARSE_MIN_SHARE


def dataset_meta_features(
    n_rows: int,
    n_cols: int,
    n_classes: int,
    missing_pct: float,
    categorical_ratio: float,
) -> dict[str, Any]:
    """The reference meta-feature block, named and with its vector form."""
    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "n_classes": int(n_classes),
        "missing_pct": float(missing_pct),
        "categorical_ratio": float(categorical_ratio),
        "vector": [
            float(n_rows),
            float(n_cols),
            float(n_classes),
            float(missing_pct),
            float(categorical_ratio),
        ],
    }
