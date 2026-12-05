"""Execution data loading: X/y construction, leakage drops, target encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neuralpilot.engine.data_loading import (
    assert_no_target_leakage,
    prepare_execution_dataset,
)
from neuralpilot.errors import DatasetError, InvalidTargetError


def test_target_is_encoded_and_never_a_feature(exec_classification_frame):
    dataset = prepare_execution_dataset(
        exec_classification_frame,
        target_column="converted",
        problem_type="classification",
        drop_columns=("target_copy",),
    )

    assert dataset.target_column == "converted"
    assert "converted" not in dataset.feature_columns
    assert dataset.class_labels == ["no", "yes"]
    assert set(dataset.target.unique()) == {0, 1}
    assert dataset.n_classes == 2
    assert_no_target_leakage(dataset.feature_columns, "converted")


def test_leakage_identifiers_and_free_text_are_dropped_with_reasons(
    exec_classification_frame,
):
    frame = exec_classification_frame.copy()
    frame["notes"] = [f"free text row {i}" for i in range(len(frame))]
    dataset = prepare_execution_dataset(
        frame,
        target_column="converted",
        problem_type="classification",
        drop_columns=("target_copy",),
    )

    assert dataset.dropped_columns["target_copy"] == "reported as target leakage"
    assert dataset.dropped_columns["customer_ref"] == "identifier column"
    assert "notes" in dataset.dropped_columns
    assert "target_copy" not in dataset.feature_columns
    assert "customer_ref" not in dataset.feature_columns
    assert all(reason for reason in dataset.dropped_columns.values())


def test_datetime_columns_are_reported_for_transformation(exec_classification_frame):
    dataset = prepare_execution_dataset(
        exec_classification_frame, target_column="converted", problem_type="classification"
    )

    assert dataset.datetime_columns == ["signup"]
    assert any("epoch" in note for note in dataset.notes)


def test_rows_with_missing_target_are_dropped_and_positions_tracked():
    frame = pd.DataFrame(
        {
            "x": [2.0, 5.0, 9.0, 12.0, 18.0, 21.0, 27.0, 33.0, 40.0, 47.0],
            "y": [0, 1] * 4 + [None, 1],
        }
    )
    dataset = prepare_execution_dataset(frame, target_column="y", problem_type="classification")

    assert dataset.n_rows == 9
    assert dataset.row_positions.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9]
    assert any("dropped 1 row" in note for note in dataset.notes)


def test_constant_and_target_duplicate_columns_are_dropped(leaky_frame):
    dataset = prepare_execution_dataset(
        leaky_frame, target_column="churn", problem_type="classification"
    )

    assert dataset.dropped_columns["churn_copy"] == "duplicate of the target column"
    assert dataset.dropped_columns["customer_id"] == "identifier column"
    assert "churn" not in dataset.feature_columns
    assert "usage" in dataset.feature_columns


def test_regression_target_is_float_and_class_labels_absent(exec_regression_frame):
    dataset = prepare_execution_dataset(
        exec_regression_frame, target_column="yield_kg", problem_type="regression"
    )

    assert dataset.class_labels is None
    assert dataset.target.dtype == np.float64
    assert dataset.n_rows == len(exec_regression_frame)


def test_missing_target_column_raises():
    frame = pd.DataFrame({"x": [1, 2, 3]})
    with pytest.raises(InvalidTargetError, match="not in the dataset"):
        prepare_execution_dataset(frame, target_column="y", problem_type="regression")


def test_single_class_classification_target_raises():
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": ["only"] * 4})
    with pytest.raises(InvalidTargetError, match="fewer than"):
        prepare_execution_dataset(frame, target_column="y", problem_type="classification")


def test_non_numeric_regression_target_raises():
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": ["a", "b", "c", "d"]})
    with pytest.raises(InvalidTargetError, match="not numeric"):
        prepare_execution_dataset(frame, target_column="y", problem_type="regression")


def test_dataset_with_no_feature_columns_raises():
    frame = pd.DataFrame({"y": [0, 1, 0, 1], "row_id": [f"r{i}" for i in range(4)]})
    with pytest.raises(DatasetError, match="nothing to train on"):
        prepare_execution_dataset(frame, target_column="y", problem_type="classification")


def test_assert_no_target_leakage_rejects_target_in_features():
    with pytest.raises(DatasetError, match="target leakage"):
        assert_no_target_leakage(["a", "b", "y"], "y")
