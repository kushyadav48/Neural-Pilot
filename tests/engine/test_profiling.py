"""Column roles, missing/cardinality counts and the reference meta-features."""

import pandas as pd
import pytest

from neuralpilot.engine.profiling import profile_dataset
from neuralpilot.errors import DatasetError, InvalidTargetError


def test_classification_roles_and_counts(classification_frame):
    profile = profile_dataset(classification_frame, target_column="churn")

    assert (profile.n_rows, profile.n_cols) == (200, 6)
    assert profile.column_names == list(classification_frame.columns)
    assert profile.target_column == "churn"
    assert profile.target_cardinality == 2
    assert set(profile.class_distribution) == {"no", "yes"}
    assert sum(profile.class_distribution.values()) == 200

    assert profile.numerical_columns == ["age", "monthly_charges"]
    assert profile.categorical_columns == ["contract", "churn"]
    assert profile.datetime_columns == ["signup_date"]
    assert profile.identifier_columns == ["customer_id"]
    assert profile.free_text_columns == []
    assert profile.constant_columns == []
    assert profile.high_cardinality_columns == []


def test_column_profiles_report_per_column_missingness(classification_frame):
    frame = classification_frame.copy()
    frame.loc[frame.index[:50], "age"] = None
    profile = profile_dataset(frame)

    age = profile.column("age")
    assert age.n_missing == 50
    assert age.missing_pct == pytest.approx(25.0)
    assert age.is_numeric is True and age.kind == "numeric"
    assert profile.column("churn").kind == "categorical"
    assert profile.column("customer_id").is_identifier is True


def test_missing_values_are_measured_per_column_and_overall(missing_frame):
    profile = profile_dataset(missing_frame)
    assert profile.column("age").missing_pct == pytest.approx(20.0)
    assert profile.column("contract").missing_pct == pytest.approx(5.0)
    # 40 missing ages + 10 missing contracts over 200 x 6 cells.
    assert profile.missing_pct == pytest.approx(50 / (200 * 6) * 100)


def test_free_text_and_constant_columns(text_frame):
    profile = profile_dataset(text_frame)

    assert profile.free_text_columns == ["message"]
    assert profile.identifier_columns == ["ticket_id"]
    assert profile.constant_columns == ["country"]
    assert profile.categorical_columns == ["priority"]
    assert profile.numerical_columns == ["resolved"]
    assert profile.column("resolved").encoded_as_categorical is True


def test_high_cardinality_categoricals_are_flagged(high_cardinality_frame):
    profile = profile_dataset(high_cardinality_frame)
    assert profile.column("zip").kind == "categorical"
    assert profile.high_cardinality_columns == ["zip"]


def test_string_timestamps_are_recognised(text_frame):
    frame = pd.DataFrame(
        {
            "when": [f"2024-01-{day:02d}" for day in range(1, 29)] + ["not a date"],
            "y": [0, 1] * 14 + [1],
        }
    )
    profile = profile_dataset(frame)
    assert profile.column("when").kind == "datetime"
    assert profile.datetime_columns == ["when"]


def test_the_meta_feature_vector_is_the_reference_representation(classification_frame):
    profile = profile_dataset(classification_frame, target_column="churn")
    assert profile.meta_features == pytest.approx([200.0, 6.0, 2.0, 0.0, 0.5])
    assert profile.meta_features[4] == pytest.approx(
        sum(column.encoded_as_categorical for column in profile.columns) / 6
    )


def test_a_regression_target_is_summarised_by_cardinality(regression_frame):
    profile = profile_dataset(regression_frame, target_column="price")
    assert profile.target_cardinality == 300
    assert profile.class_distribution == {}
    assert profile.meta_features[:3] == pytest.approx([300.0, 4.0, 300.0])


def test_profiling_without_a_target_has_no_class_information(classification_frame):
    profile = profile_dataset(classification_frame)
    assert profile.target_column is None
    assert profile.target_cardinality is None
    assert profile.class_distribution == {}
    assert profile.meta_features[2] == 0.0


def test_profiling_is_deterministic(classification_frame):
    first = profile_dataset(classification_frame, target_column="churn")
    second = profile_dataset(classification_frame, target_column="churn")
    assert first.model_dump() == second.model_dump()


def test_profiling_does_not_modify_the_dataset(classification_frame):
    before = classification_frame.copy(deep=True)
    profile_dataset(classification_frame, target_column="churn")
    pd.testing.assert_frame_equal(classification_frame, before)


def test_an_unknown_target_is_rejected(classification_frame):
    with pytest.raises(InvalidTargetError):
        profile_dataset(classification_frame, target_column="missing_column")


def test_empty_and_duplicate_column_frames_are_rejected():
    with pytest.raises(DatasetError):
        profile_dataset(pd.DataFrame())
    duplicated = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(DatasetError):
        profile_dataset(duplicated)
