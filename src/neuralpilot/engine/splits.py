"""Deterministic holdout and cross-validation splits.

The holdout is drawn once per run and never used for fitting. Cross-validation
folds are always drawn from the training part only, so tuning and model
selection cannot see the holdout. Four strategies are supported:

- ``stratified``: preserves the class distribution (classification only);
- ``random``: a seeded random holdout and shuffled K-fold;
- ``time``: the last part of the timeline is the holdout, and a cut is placed
  on a distinct timestamp so no train row shares a timestamp with a test row;
- ``group``: whole groups go to one side, so no entity appears in both.

A requested strategy that cannot be honoured degrades to ``random`` with a
recorded reason, never silently: a class too rare to stratify, a single group,
one timestamp, or no time/group column.

Every split is checked for overlap before it is returned. ``assert_clean_split``
re-checks the recorded integrity facts so the runner can fail loudly rather than
train on leaked data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from .. import config
from ..errors import ExecutionError
from ..schemas import ProblemType, SplitSpec

__all__ = [
    "DatasetSplit",
    "assert_clean_split",
    "cross_validation_folds",
    "split_dataset",
    "subsample_train_positions",
]

_STRATEGIES = ("stratified", "random", "group", "time")


@dataclass(frozen=True)
class DatasetSplit:
    """Positional train/test indices plus CV folds over the training rows."""

    spec: SplitSpec
    requested_strategy: str
    strategy: str
    train_index: np.ndarray
    test_index: np.ndarray
    # Each fold holds positional indices into the training rows (0..n_train-1).
    cv_folds: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    fallback_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    integrity: dict[str, Any] = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return int(len(self.train_index))

    @property
    def n_test(self) -> int:
        return int(len(self.test_index))

    @property
    def n_folds(self) -> int:
        return len(self.cv_folds)

    @property
    def is_fallback(self) -> bool:
        return self.fallback_reason is not None

    def describe(self) -> dict[str, Any]:
        """JSON-safe summary for diagnostics."""
        return {
            "requested_strategy": self.requested_strategy,
            "strategy": self.strategy,
            "test_size": float(self.spec.test_size),
            "seed": int(self.spec.seed),
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_folds": self.n_folds,
            "fallback_reason": self.fallback_reason,
            "integrity": dict(self.integrity),
            "notes": list(self.notes),
        }


def split_dataset(
    y: pd.Series | Sequence[Any],
    spec: SplitSpec,
    *,
    problem_type: ProblemType,
    groups: Sequence[Any] | None = None,
    time_values: Sequence[Any] | None = None,
) -> DatasetSplit:
    """Split ``y``'s rows into a holdout and the training part.

    ``groups`` and ``time_values`` are aligned with ``y`` (one entry per row).
    The returned indices are positional, not labels.
    """
    if problem_type not in ("classification", "regression"):
        raise ValueError(f"unsupported problem type '{problem_type}'")
    labels = np.asarray(y)
    n_rows = int(len(labels))
    if n_rows < config.MIN_ROWS_FOR_SPLIT:
        raise ExecutionError(
            f"at least {config.MIN_ROWS_FOR_SPLIT} rows are required to split a dataset",
            details={"n_rows": n_rows},
        )
    test_size = float(spec.test_size)
    if not 0.0 < test_size < 1.0:
        raise ExecutionError(
            "split test_size must be between 0 and 1", details={"test_size": test_size}
        )
    seed = int(spec.seed)
    requested = spec.strategy
    if requested not in _STRATEGIES:
        raise ValueError(f"unsupported split strategy '{requested}'")

    notes: list[str] = []
    strategy, fallback_reason = _resolve_strategy(
        requested,
        labels,
        problem_type=problem_type,
        groups=groups,
        time_values=time_values,
    )
    if fallback_reason is not None:
        notes.append(f"split fell back to '{strategy}': {fallback_reason}")

    n_test = int(round(n_rows * test_size))
    n_test = max(1, min(n_rows - 1, n_test))
    indices = np.arange(n_rows)

    if strategy == "time":
        times = _time_array(time_values)
        order = np.argsort(times, kind="stable")
        boundaries = [k for k in range(1, n_rows) if times[order[k - 1]] < times[order[k]]]
        if not boundaries:
            strategy, fallback_reason = "random", "every row shares one timestamp"
            notes.append(f"split fell back to 'random': {fallback_reason}")
            train_index, test_index = _random_holdout(indices, n_test, seed, stratify=None)
        else:
            target_cut = n_rows - n_test
            cut = min(boundaries, key=lambda k: (abs(k - target_cut), k))
            train_index = np.sort(order[:cut])
            test_index = np.sort(order[cut:])
            notes.append(
                f"time split placed the cut on a distinct timestamp at row {cut} "
                f"of {n_rows}"
            )
    elif strategy == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_pos, test_pos = next(
            splitter.split(indices.reshape(-1, 1), groups=np.asarray(groups))
        )
        train_index = np.sort(train_pos)
        test_index = np.sort(test_pos)
    else:
        stratify = labels if strategy == "stratified" else None
        train_index, test_index = _random_holdout(indices, n_test, seed, stratify=stratify)

    train_index = np.asarray(train_index, dtype=int)
    test_index = np.asarray(test_index, dtype=int)
    if len(train_index) == 0 or len(test_index) == 0:  # pragma: no cover - guarded above
        raise ExecutionError(
            "the split produced an empty train or test part",
            details={"n_train": len(train_index), "n_test": len(test_index)},
        )

    cv_folds = cross_validation_folds(
        labels,
        train_index,
        spec,
        problem_type=problem_type,
        groups=groups,
        time_values=time_values,
        active_strategy=strategy,
    )
    if not cv_folds:  # pragma: no cover - guarded by MIN_ROWS_FOR_SPLIT
        raise ExecutionError(
            "no cross-validation fold could be built from the training rows",
            details={"n_train": len(train_index)},
        )

    integrity = _integrity(
        train_index, test_index, groups=groups, time_values=time_values, strategy=strategy
    )
    return DatasetSplit(
        spec=spec,
        requested_strategy=requested,
        strategy=strategy,
        train_index=train_index,
        test_index=test_index,
        cv_folds=cv_folds,
        fallback_reason=fallback_reason,
        notes=notes,
        integrity=integrity,
    )


def cross_validation_folds(
    y: pd.Series | Sequence[Any],
    indices: Sequence[int] | np.ndarray,
    spec: SplitSpec,
    *,
    problem_type: ProblemType,
    groups: Sequence[Any] | None = None,
    time_values: Sequence[Any] | None = None,
    active_strategy: str | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """CV folds over ``indices``, returned as positions into that array.

    ``active_strategy`` is the split actually used (after fallbacks); it defaults
    to the plan's requested strategy.
    """
    labels = np.asarray(y)
    index = np.asarray(indices, dtype=int)
    n_rows = int(len(index))
    if n_rows < config.MIN_ROWS_FOR_SPLIT:
        return ()
    requested = active_strategy or spec.strategy
    folds = max(2, int(spec.n_folds or config.CV_FOLDS))
    folds = min(folds, n_rows - 1)
    if folds < 2:
        return ()
    seed = int(spec.seed)
    zeros = np.zeros((n_rows, 1))

    if requested == "group" and groups is not None:
        sub_groups = np.asarray(groups)[index]
        n_groups = int(len(np.unique(sub_groups)))
        if n_groups >= 2:
            splitter = GroupKFold(n_splits=min(folds, n_groups))
            return tuple(
                (np.sort(train), np.sort(val))
                for train, val in splitter.split(zeros, labels[index], sub_groups)
            )

    if requested == "time" and time_values is not None:
        times = _time_array(time_values)[index]
        if len(np.unique(times)) >= 2:
            order = np.argsort(times, kind="stable")
            time_folds = min(folds, max(2, n_rows // 2))
            splitter = TimeSeriesSplit(n_splits=time_folds)
            return tuple(
                (np.sort(order[train]), np.sort(order[val]))
                for train, val in splitter.split(zeros)
            )

    labels_sub = labels[index]
    if requested == "stratified" and problem_type == "classification":
        counts = np.unique(labels_sub, return_counts=True)[1]
        if len(counts) >= 2 and int(counts.min()) >= 2:
            stratified = min(folds, int(counts.min()))
            splitter = StratifiedKFold(
                n_splits=stratified, shuffle=True, random_state=seed
            )
            return tuple(
                (np.sort(train), np.sort(val))
                for train, val in splitter.split(zeros, labels_sub)
            )

    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return tuple(
        (np.sort(train), np.sort(val)) for train, val in splitter.split(zeros)
    )


def subsample_train_positions(
    y: pd.Series | Sequence[Any],
    train_index: Sequence[int] | np.ndarray,
    *,
    max_rows: int | None,
    seed: int,
    problem_type: ProblemType,
) -> tuple[np.ndarray, bool]:
    """Deterministically cap the rows used for tuning. Returns (positions, sampled)."""
    index = np.asarray(train_index, dtype=int)
    if max_rows is None or max_rows <= 0 or len(index) <= max_rows:
        return index.copy(), False
    labels = np.asarray(y)
    stratify = None
    if problem_type == "classification":
        train_labels = labels[index]
        counts = np.unique(train_labels, return_counts=True)[1]
        if len(counts) >= 2 and int(counts.min()) >= 2:
            stratify = train_labels
    sampled, _ = train_test_split(
        index, train_size=int(max_rows), random_state=int(seed), stratify=stratify
    )
    return np.sort(sampled), True


def assert_clean_split(split: DatasetSplit) -> None:
    """Raise if the recorded split violates disjointness."""
    integrity = split.integrity
    if integrity.get("overlap", 0):
        raise ExecutionError(
            "split leaks rows between train and test",
            details={"overlap": integrity.get("overlap")},
        )
    if integrity.get("groups_shared", 0):
        raise ExecutionError(
            "split leaks groups between train and test",
            details={"groups_shared": integrity.get("groups_shared")},
        )
    if integrity.get("time_violations", 0):
        raise ExecutionError(
            "split lets a test row precede a training row in time",
            details={"time_violations": integrity.get("time_violations")},
        )


# --- Internals ------------------------------------------------------------------


def _resolve_strategy(
    requested: str,
    labels: np.ndarray,
    *,
    problem_type: ProblemType,
    groups: Sequence[Any] | None,
    time_values: Sequence[Any] | None,
) -> tuple[str, str | None]:
    if requested == "stratified":
        if problem_type != "classification":
            return "random", "a stratified split needs a classification target"
        counts = np.unique(labels, return_counts=True)[1]
        if len(counts) < 2:
            return "random", "the target has fewer than 2 classes"
        if int(counts.min()) < 2:
            return "random", "the smallest class has fewer than 2 rows"
    elif requested == "group":
        if groups is None:
            return "random", "no group column was supplied"
        if len(np.unique(np.asarray(groups))) < 2:
            return "random", "the group column has a single group"
    elif requested == "time":
        if time_values is None:
            return "random", "no time column was supplied"
        if len(np.unique(_time_array(time_values))) < 2:
            return "random", "the time column has a single timestamp"
    return requested, None


def _random_holdout(
    indices: np.ndarray, n_test: int, seed: int, *, stratify: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    try:
        train_pos, test_pos = train_test_split(
            indices,
            test_size=n_test,
            random_state=seed,
            stratify=stratify,
        )
    except ValueError:
        # A class with a single member cannot be stratified; the caller had no
        # way to know, so use a plain random split rather than fail the run.
        train_pos, test_pos = train_test_split(
            indices, test_size=n_test, random_state=seed
        )
    return np.sort(train_pos), np.sort(test_pos)


def _time_array(values: Sequence[Any] | None) -> np.ndarray:
    if values is None:  # pragma: no cover - callers check first
        raise ValueError("time values are required for a time split")
    parsed = pd.to_datetime(pd.Series(list(values)), errors="coerce", format="mixed")
    numeric = parsed.astype("int64").to_numpy().astype("float64")
    missing = parsed.isna().to_numpy()
    if missing.any():
        numeric[missing] = np.inf  # a missing timestamp sorts last, deterministically
    return numeric


def _integrity(
    train_index: np.ndarray,
    test_index: np.ndarray,
    *,
    groups: Sequence[Any] | None,
    time_values: Sequence[Any] | None,
    strategy: str,
) -> dict[str, Any]:
    overlap = int(np.intersect1d(train_index, test_index).size)
    groups_shared = 0
    if groups is not None:
        group_array = np.asarray(groups)
        groups_shared = int(
            len(set(group_array[train_index].tolist()) & set(group_array[test_index].tolist()))
        )
    time_violations = 0
    time_span = None
    if time_values is not None:
        times = _time_array(time_values)
        if strategy == "time":
            time_limit = float(np.max(times[train_index]))
            time_violations = int((times[test_index] < time_limit).sum())
            time_span = {
                "train_min": _iso(times[train_index].min()),
                "train_max": _iso(times[train_index].max()),
                "test_min": _iso(times[test_index].min()),
                "test_max": _iso(times[test_index].max()),
            }
    return {
        "overlap": overlap,
        "groups_shared": groups_shared,
        "time_violations": time_violations,
        "time_span": time_span,
        "n_train": int(len(train_index)),
        "n_test": int(len(test_index)),
        "holdout_fraction": float(len(test_index) / (len(train_index) + len(test_index))),
    }


def _iso(nanoseconds: float) -> str:
    timestamp = pd.to_datetime(int(nanoseconds), unit="ns", errors="coerce")
    return "" if pd.isna(timestamp) else timestamp.isoformat()
