"""Splitting: stratified/random/group/time, CV folds, leakage guards."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from neuralpilot.engine import splits
from neuralpilot.errors import ExecutionError
from neuralpilot.schemas import SplitSpec


def _binary_target(n: int = 200, share: float = 0.4) -> pd.Series:
    cut = int(n * share)
    return pd.Series(["yes"] * cut + ["no"] * (n - cut))


def _spec(**overrides) -> SplitSpec:
    values = {"strategy": "stratified", "test_size": 0.25, "n_folds": 3, "seed": 7}
    values.update(overrides)
    return SplitSpec(**values)


def test_stratified_holdout_keeps_classes_and_never_overlaps():
    target = _binary_target()
    split = splits.split_dataset(target, _spec(), problem_type="classification")

    assert split.strategy == "stratified"
    assert split.n_test == 50
    assert set(split.train_index).isdisjoint(set(split.test_index))
    assert split.integrity["overlap"] == 0

    train_share = (target.iloc[split.train_index] == "yes").mean()
    test_share = (target.iloc[split.test_index] == "yes").mean()
    assert abs(train_share - test_share) < 0.06


def test_random_split_for_regression_is_seeded():
    target = pd.Series(np.arange(120, dtype=float))
    first = splits.split_dataset(target, _spec(strategy="random"), problem_type="regression")
    second = splits.split_dataset(target, _spec(strategy="random"), problem_type="regression")

    assert np.array_equal(first.train_index, second.train_index)
    assert np.array_equal(first.test_index, second.test_index)


def test_time_split_places_cut_on_a_distinct_timestamp():
    target = pd.Series(np.zeros(100))
    times = pd.date_range("2024-01-01", periods=100, freq="D")
    split = splits.split_dataset(
        target,
        _spec(strategy="time", test_size=0.2, time_column="when"),
        problem_type="regression",
        time_values=times,
    )

    assert split.strategy == "time"
    assert times[split.train_index].max() < times[split.test_index].min()
    assert split.integrity["time_violations"] == 0


def test_time_split_avoids_splitting_equal_timestamps():
    target = pd.Series(np.zeros(60))
    times = pd.Series(["2024-01-01"] * 30 + ["2024-01-02"] * 30)
    split = splits.split_dataset(
        target,
        _spec(strategy="time", test_size=0.3),
        problem_type="regression",
        time_values=times,
    )

    train_last = times.iloc[split.train_index].max()
    test_first = times.iloc[split.test_index].min()
    assert train_last < test_first


def test_group_split_keeps_whole_groups_on_one_side():
    target = pd.Series(np.zeros(100))
    groups = pd.Series(np.repeat(np.arange(20), 5))
    split = splits.split_dataset(
        target,
        _spec(strategy="group", test_size=0.25, group_column="account"),
        problem_type="regression",
        groups=groups,
    )

    assert split.strategy == "group"
    assert split.integrity["groups_shared"] == 0
    assert set(groups.iloc[split.train_index]).isdisjoint(set(groups.iloc[split.test_index]))


@pytest.mark.parametrize(
    ("strategy", "problem_type", "groups", "times"),
    [
        ("stratified", "regression", None, None),
        ("group", "regression", None, None),
        ("time", "regression", None, None),
    ],
)
def test_unusable_strategy_falls_back_to_random(strategy, problem_type, groups, times):
    target = pd.Series(np.arange(80, dtype=float))
    split = splits.split_dataset(
        target,
        _spec(strategy=strategy),
        problem_type=problem_type,
        groups=groups,
        time_values=times,
    )

    assert split.strategy == "random"
    assert split.fallback_reason is not None
    assert any("fell back" in note for note in split.notes)


def test_stratified_falls_back_when_a_class_has_one_row():
    target = pd.Series(["common"] * 80 + ["rare"])
    split = splits.split_dataset(target, _spec(), problem_type="classification")

    assert split.strategy == "random"
    assert "smallest class" in split.fallback_reason


def test_cv_folds_are_built_from_training_rows_only():
    target = _binary_target(160)
    split = splits.split_dataset(target, _spec(), problem_type="classification")

    train_positions = set(range(split.n_train))
    for fold_train, fold_val in split.cv_folds:
        assert set(fold_train.tolist()) <= train_positions
        assert set(fold_val.tolist()) <= train_positions
        assert set(fold_train.tolist()).isdisjoint(set(fold_val.tolist()))
        assert len(fold_val) > 0


def test_time_cv_folds_respect_time_order():
    target = pd.Series(np.zeros(120))
    times = pd.date_range("2024-01-01", periods=120, freq="D")
    split = splits.split_dataset(
        target,
        _spec(strategy="time", test_size=0.2, time_column="when"),
        problem_type="regression",
        time_values=times,
    )

    ordered_train = np.sort(split.train_index)
    fold_train, fold_val = split.cv_folds[-1]
    train_times = times.to_numpy()[ordered_train[fold_train]]
    val_times = times.to_numpy()[ordered_train[fold_val]]
    assert train_times.max() < val_times.min()


def test_hpo_subsample_is_bounded_and_reproducible():
    target = _binary_target(400)
    train_index = np.arange(300)
    first, sampled = splits.subsample_train_positions(
        target, train_index, max_rows=120, seed=11, problem_type="classification"
    )
    second, _ = splits.subsample_train_positions(
        target, train_index, max_rows=120, seed=11, problem_type="classification"
    )

    assert sampled is True
    assert len(first) == 120
    assert np.array_equal(first, second)
    assert set(first.tolist()) <= set(train_index.tolist())


def test_subsample_is_a_no_op_below_the_budget():
    target = _binary_target(50)
    positions, sampled = splits.subsample_train_positions(
        target, np.arange(40), max_rows=1_000, seed=1, problem_type="classification"
    )

    assert sampled is False
    assert np.array_equal(positions, np.arange(40))


def test_assert_clean_split_rejects_recorded_overlap():
    target = _binary_target()
    split = splits.split_dataset(target, _spec(), problem_type="classification")
    splits.assert_clean_split(split)

    tampered = dataclasses.replace(
        split, integrity={**split.integrity, "overlap": 2}
    )
    with pytest.raises(ExecutionError, match="leaks rows"):
        splits.assert_clean_split(tampered)


def test_too_few_rows_is_an_error():
    with pytest.raises(ExecutionError, match="at least"):
        splits.split_dataset(
            pd.Series([0, 1]), _spec(), problem_type="classification"
        )
