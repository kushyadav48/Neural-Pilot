"""Dataset meta-features: the column summary and retrieval vector.

Meta-features are the only view of the data an agent ever sees, so the contract
is narrow on purpose: names, dtypes, cardinality and missing share, never rows.
"""

import pandas as pd
import pytest

from neuralpilot.meta_features import (
    DatasetMetaFeatures,
    extract_meta_features,
    is_categorical_column,
    is_text_column,
)


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [float(i) for i in range(100)],
            "visits": [0.0, 1.0] * 50,  # low-cardinality numeric -> categorical-ish
            "plan": ["basic", "pro"] * 50,
            "churn": ["no"] * 90 + ["yes"] * 10,
        }
    )


def test_shape_and_shares_are_measured():
    features = extract_meta_features(frame(), target_column="churn")
    assert (features.n_rows, features.n_cols) == (100, 4)
    assert features.n_classes == 2
    assert features.missing_pct == pytest.approx(0.0)
    # visits, plan and the target itself are categorical.
    assert features.categorical_ratio == pytest.approx(3 / 4)


def test_column_summary_never_contains_raw_rows():
    features = extract_meta_features(frame(), target_column="churn")
    assert len(features.columns) == 4
    for column in features.columns:
        assert set(column) == {"name", "dtype", "n_unique", "missing_pct", "is_categorical"}
    by_name = {column["name"]: column for column in features.columns}
    assert by_name["age"]["n_unique"] == 100 and by_name["age"]["is_categorical"] is False
    assert by_name["plan"]["is_categorical"] is True
    assert by_name["churn"]["n_unique"] == 2


def test_missing_share_is_a_percentage_of_all_cells():
    df = frame()
    df.loc[:49, "age"] = None
    features = extract_meta_features(df)
    assert features.missing_pct == pytest.approx(50 / 400 * 100)


def test_target_aware_extras_describe_the_label():
    features = extract_meta_features(frame(), target_column="churn")
    assert features.minority_class_ratio == pytest.approx(0.1)
    assert features.max_cardinality == 2  # plan, visits
    assert features.target_skew is None  # string target
    assert features.text_ratio == pytest.approx(0.0)
    assert features.datetime_present is False
    assert features.mean_abs_skew_numeric is not None


def test_a_numeric_target_reports_its_skew():
    df = pd.DataFrame({"x": [float(i) for i in range(100)], "y": [float(i) for i in range(100)]})
    features = extract_meta_features(df, target_column="y")
    assert features.target_skew == pytest.approx(float(df["y"].skew()))
    assert features.n_classes == 100


def test_high_cardinality_strings_count_as_text_not_categories():
    df = pd.DataFrame(
        {
            "note": [f"ticket {i} mentions the billing page" for i in range(100)],
            "y": [0, 1] * 50,
        }
    )
    features = extract_meta_features(df, target_column="y")
    assert features.text_ratio == pytest.approx(1.0)


def test_datetime_features_are_flagged_but_not_categorical():
    df = pd.DataFrame(
        {
            "when": pd.date_range("2026-01-01", periods=60, freq="D"),
            "y": [0, 1] * 30,
        }
    )
    features = extract_meta_features(df, target_column="y")
    assert features.datetime_present is True
    assert is_categorical_column(df["when"]) is False


def test_meta_features_without_a_target_are_still_complete():
    features = extract_meta_features(frame())
    assert features.n_classes == 0 and features.minority_class_ratio is None
    assert features.target_skew is None


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pd.Series(["a", "b", "a"]), True),
        (pd.Series(pd.Categorical(["a", "b"])), True),
        (pd.Series([True, False]), True),
        (pd.Series([0.0, 1.0] * 50), True),  # 2 unique over 100 rows
        (pd.Series([float(i) for i in range(100)]), False),
    ],
)
def test_is_categorical_column(series, expected):
    assert is_categorical_column(series) is expected


def test_is_text_column_needs_mostly_distinct_strings():
    distinct = pd.Series([f"value {i}" for i in range(100)])
    repeated = pd.Series(["basic", "pro"] * 50)
    numbers = pd.Series([float(i) for i in range(100)])
    assert is_text_column(distinct) is True
    assert is_text_column(repeated) is False
    assert is_text_column(numbers) is False


def test_vector_and_dict_carry_the_retrieval_fields():
    features = extract_meta_features(frame(), target_column="churn")
    assert features.vector() == pytest.approx([100.0, 4.0, 2.0, 0.0, 0.75])
    payload = features.to_dict()
    assert payload["vector"] == features.vector()
    assert set(payload) == set(DatasetMetaFeatures.__dataclass_fields__) | {"vector"}
    assert payload["columns"][0]["name"] == "age"
