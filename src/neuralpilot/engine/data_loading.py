"""Prepare a dataset for execution: feature matrix, encoded target, dropped columns.

The loader (``engine/loader.py``) turns bytes into a DataFrame; this module turns
that DataFrame into the arrays the execution engine uses. It is the last place a
raw dataset is inspected, so it is also where structural leakage is stopped:

- the target column is never a feature;
- a column that is a byte-for-byte copy of the target is dropped;
- constant columns, identifier-like columns and free-text columns are dropped
  (they carry no usable signal and would encode the row identity);
- explicit ``drop_columns`` — the data-quality leakage suspects — are dropped.

Every removal is recorded with a reason, so execution diagnostics can explain
exactly which columns the model saw and why the others were left out.

Classification targets are label-encoded deterministically (sorted classes) so
that every estimator, including XGBoost, receives numeric labels; the original
labels are kept on the result for reporting. Regression targets are coerced to
float and rows with a missing target are dropped — never imputed.

``load_execution_frame`` is the thin CSV entry point, kept here so the execution
package has one data-loading seam instead of importing ``loader`` everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ..errors import DatasetError, InvalidTargetError
from ..schemas import ProblemType
from .loader import CSVSource, LoadedDataset, load_csv
from .profiling import DatasetProfile, profile_dataset

__all__ = [
    "ExecutionDataset",
    "assert_no_target_leakage",
    "load_execution_frame",
    "prepare_execution_dataset",
]

_MIN_CLASSES = 2


@dataclass(frozen=True)
class ExecutionDataset:
    """Feature matrix, encoded target and the provenance of the columns used."""

    features: pd.DataFrame
    target: pd.Series
    feature_columns: list[str]
    dropped_columns: dict[str, str]
    target_column: str
    problem_type: ProblemType
    profile: DatasetProfile
    # Positional indices of the kept rows in the caller's original frame.
    row_positions: np.ndarray
    class_labels: list[str] | None
    notes: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return int(len(self.features))

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])

    @property
    def n_classes(self) -> int:
        return len(self.class_labels or [])

    def describe(self) -> dict:
        """JSON-safe summary for diagnostics."""
        return {
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "target_column": self.target_column,
            "problem_type": self.problem_type,
            "feature_columns": list(self.feature_columns),
            "dropped_columns": dict(self.dropped_columns),
            "datetime_columns": list(self.datetime_columns),
            "class_labels": list(self.class_labels or []),
            "notes": list(self.notes),
        }


def load_execution_frame(
    source: CSVSource, *, name: str | None = None
) -> LoadedDataset:
    """Read a CSV through the shared loader (encodings, delimiters, limits)."""
    return load_csv(source, name=name)


def prepare_execution_dataset(
    frame: pd.DataFrame,
    *,
    target_column: str,
    problem_type: ProblemType,
    drop_columns: Sequence[str] = (),
    drop_identifiers: bool = True,
    drop_free_text: bool = True,
) -> ExecutionDataset:
    """Build the execution view of ``frame`` without modifying it."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("execution data loading needs a pandas DataFrame")
    if problem_type not in ("classification", "regression"):
        raise ValueError(f"unsupported problem type '{problem_type}'")
    if target_column not in frame.columns:
        raise InvalidTargetError(
            f"target column '{target_column}' is not in the dataset",
            details={"target": target_column},
        )
    if frame.columns.duplicated().any():
        duplicates = sorted({str(c) for c in frame.columns[frame.columns.duplicated()]})
        raise DatasetError(
            "cannot execute a plan on duplicate column names",
            details={"columns": duplicates},
        )

    profile = profile_dataset(frame, target_column=target_column)
    raw_target = frame[target_column]
    present = raw_target.notna()
    notes: list[str] = []
    if not bool(present.any()):
        raise InvalidTargetError(
            f"target column '{target_column}' has no values",
            details={"target": target_column},
        )
    dropped_rows = int((~present).sum())
    if dropped_rows:
        notes.append(
            f"dropped {dropped_rows} row(s) whose '{target_column}' value is missing"
        )

    target_values = raw_target[present]
    if problem_type == "classification":
        if int(target_values.nunique()) < _MIN_CLASSES:
            raise InvalidTargetError(
                f"classification target '{target_column}' has fewer than "
                f"{_MIN_CLASSES} classes",
                details={"target": target_column},
            )
        encoder = LabelEncoder().fit(target_values.to_numpy())
        class_labels = [str(value) for value in encoder.classes_]
        target = pd.Series(
            encoder.transform(target_values.to_numpy()).astype("int64"),
            name=target_column,
        )
    else:
        coerced = pd.to_numeric(raw_target, errors="coerce")
        if coerced[present].isna().any() or int(coerced.notna().sum()) < 2:
            raise InvalidTargetError(
                f"regression target '{target_column}' is not numeric",
                details={"target": target_column, "dtype": str(raw_target.dtype)},
            )
        class_labels = None
        target = pd.Series(
            coerced[present].astype("float64"), name=target_column
        )

    rows = frame.loc[present]
    drop_reasons = _column_drop_reasons(
        rows,
        profile=profile,
        target_column=target_column,
        target_values=target_values,
        drop_columns=drop_columns,
        drop_identifiers=drop_identifiers,
        drop_free_text=drop_free_text,
    )
    feature_columns = [
        str(name)
        for name in rows.columns
        if name != target_column and str(name) not in drop_reasons
    ]
    if not feature_columns:
        raise DatasetError(
            "every column was dropped or used as the target; there is nothing to train on",
            details={"dropped_columns": drop_reasons},
        )

    features = rows.loc[:, feature_columns].reset_index(drop=True)
    target = target.reset_index(drop=True)
    datetime_columns = [
        column.name
        for column in profile.columns
        if column.is_datetime and column.name in feature_columns
    ]

    notes.extend(
        f"dropped column '{name}' ({reason})" for name, reason in drop_reasons.items()
    )
    if datetime_columns:
        notes.append(
            "datetime column(s) " + ", ".join(datetime_columns) + " converted to epoch seconds"
        )

    return ExecutionDataset(
        features=features,
        target=target,
        feature_columns=list(feature_columns),
        dropped_columns=drop_reasons,
        target_column=target_column,
        problem_type=problem_type,
        profile=profile,
        row_positions=np.flatnonzero(present.to_numpy()),
        class_labels=class_labels,
        notes=notes,
        datetime_columns=datetime_columns,
    )


def assert_no_target_leakage(feature_columns: Sequence[str], target_column: str) -> None:
    """Fail loudly if the target somehow survived into the feature list."""
    if target_column in set(feature_columns):
        raise DatasetError(
            f"target column '{target_column}' is also a feature; this is target leakage",
            details={"target": target_column},
        )


# --- Column decisions -----------------------------------------------------------


def _column_drop_reasons(
    rows: pd.DataFrame,
    *,
    profile: DatasetProfile,
    target_column: str,
    target_values: pd.Series,
    drop_columns: Sequence[str],
    drop_identifiers: bool,
    drop_free_text: bool,
) -> dict[str, str]:
    explicit = {str(name) for name in drop_columns}
    reasons: dict[str, str] = {}

    for column in profile.columns:
        name = column.name
        if name == target_column:
            continue
        if name in explicit:
            reasons[name] = "reported as target leakage"
            continue
        if name not in rows.columns:  # pragma: no cover - profile mirrors the frame
            continue
        if column.is_constant:
            reasons[name] = "constant column"
            continue
        if drop_identifiers and column.is_identifier:
            reasons[name] = "identifier column"
            continue
        if drop_free_text and column.is_free_text:
            reasons[name] = "free-text column"
            continue
        if _matches_target(rows[name], target_values):
            reasons[name] = "duplicate of the target column"
    return reasons


def _matches_target(column: pd.Series, target: pd.Series) -> bool:
    left = column.to_numpy()
    right = target.to_numpy()
    if left.shape != right.shape:
        return False
    try:
        return bool(np.array_equal(left, right, equal_nan=True))
    except TypeError:  # object arrays without equal_nan support
        return bool(np.array_equal(left, right))


def _existing_path(source: Path) -> Path:  # pragma: no cover - helper for callers
    path = Path(source)
    if not path.exists():
        raise DatasetError(f"dataset path '{path}' does not exist")
    return path
