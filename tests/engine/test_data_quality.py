"""Data-quality findings: missingness, duplicates, imbalance, leakage."""

import numpy as np
import pandas as pd
import pytest

from neuralpilot.engine.data_quality import analyze_quality
from neuralpilot.engine.profiling import profile_dataset
from neuralpilot.errors import InvalidTargetError


def codes(report):
    return {issue.code for issue in report.issues}


def test_missing_values_and_duplicate_records_are_reported(classification_frame):
    frame = classification_frame.copy()
    frame.loc[frame.index[:40], "age"] = np.nan
    frame = pd.concat([frame, frame.iloc[:5]], ignore_index=True)

    profile = profile_dataset(frame)
    report = analyze_quality(frame, profile)

    assert report.n_duplicate_rows == 5
    assert report.duplicate_pct == pytest.approx(100 * 5 / 205)
    assert [column.column for column in report.missing_columns] == ["age"]
    # The five duplicated rows also carry the missing age, so 45 cells are empty.
    assert report.missing_columns[0].n_missing == 45
    assert {"missing_values", "duplicate_rows"} <= codes(report)
    assert any("5 duplicate row" in issue.message for issue in report.issues)


def test_no_findings_on_a_clean_dataset(classification_frame):
    profile = profile_dataset(classification_frame, target_column="churn")
    report = analyze_quality(classification_frame, profile, target_column="churn")

    assert report.n_duplicate_rows == 0
    assert report.missing_columns == []
    assert report.class_imbalance_ratio is not None
    assert report.class_imbalance_ratio > 1.0
    assert "class_imbalance" not in codes(report)
    assert report.leakage_suspects == []


def test_class_imbalance_is_measured_and_flagged(imbalanced_frame):
    profile = profile_dataset(imbalanced_frame, target_column="outcome")
    report = analyze_quality(imbalanced_frame, profile, target_column="outcome")

    assert report.class_distribution == {"common": 190, "rare": 10}
    assert report.class_imbalance_ratio == pytest.approx(19.0)
    assert report.minority_class_ratio == pytest.approx(0.05)
    assert "class_imbalance" in codes(report)


def test_identifiers_and_high_cardinality_are_listed(high_cardinality_frame):
    frame = high_cardinality_frame.assign(
        customer_id=[f"C{i}" for i in range(200)],
        label=[0, 1] * 100,
    )
    profile = profile_dataset(frame, target_column="label")
    report = analyze_quality(frame, profile, target_column="label")

    assert report.potential_identifiers == ["customer_id"]
    assert report.high_cardinality_columns == ["zip"]
    assert {"potential_identifiers", "high_cardinality_categorical"} <= codes(report)


def test_an_identifier_target_is_unusable(classification_frame):
    profile = profile_dataset(classification_frame, target_column="customer_id")
    report = analyze_quality(classification_frame, profile, target_column="customer_id")

    unusable = [issue for issue in report.issues if issue.code == "unusable_target"]
    assert unusable and unusable[0].severity == "error"


def test_missing_target_values_are_flagged(classification_frame):
    frame = classification_frame.copy()
    frame.loc[frame.index[:5], "churn"] = None
    profile = profile_dataset(frame, target_column="churn")
    report = analyze_quality(frame, profile, target_column="churn")

    missing_target = [issue for issue in report.issues if issue.code == "missing_target"]
    assert missing_target and missing_target[0].severity == "warning"


def test_target_leakage_shapes_are_detected(leaky_frame):
    profile = profile_dataset(leaky_frame, target_column="churn")
    report = analyze_quality(leaky_frame, profile, target_column="churn")
    reasons = {suspect.column: suspect.reason for suspect in report.leakage_suspects}

    assert reasons["churn_copy"] == "duplicate_of_target"
    assert reasons["churn_reason"] == "name_overlap"
    assert reasons["plan_code"] == "perfect_separation"
    assert "target_leakage" in codes(report)
    assert all(0.0 <= suspect.score <= 1.0 for suspect in report.leakage_suspects)


def test_near_perfect_correlation_is_detected_for_numeric_targets(leaky_regression_frame):
    profile = profile_dataset(leaky_regression_frame, target_column="price")
    report = analyze_quality(leaky_regression_frame, profile, target_column="price")
    reasons = {suspect.column: suspect.reason for suspect in report.leakage_suspects}

    assert reasons["price_dup"] == "duplicate_of_target"
    assert reasons["doubled_value"] == "near_perfect_correlation"
    # A strong but legitimate predictor is not labelled as leakage.
    assert "area" not in reasons


def test_without_a_target_only_dataset_checks_run(classification_frame):
    profile = profile_dataset(classification_frame)
    report = analyze_quality(classification_frame, profile)

    assert report.target_column is None
    assert report.leakage_suspects == []
    assert report.class_distribution == {}
    assert report.class_imbalance_ratio is None
    assert "potential_identifiers" in codes(report)


def test_quality_analysis_is_deterministic_and_does_not_modify_rows(leaky_frame):
    before = leaky_frame.copy(deep=True)
    profile = profile_dataset(leaky_frame)
    first = analyze_quality(leaky_frame, profile, target_column="churn")
    second = analyze_quality(leaky_frame, profile, target_column="churn")

    assert first.model_dump() == second.model_dump()
    pd.testing.assert_frame_equal(leaky_frame, before)


def test_an_unknown_target_is_rejected(classification_frame):
    profile = profile_dataset(classification_frame)
    with pytest.raises(InvalidTargetError):
        analyze_quality(classification_frame, profile, target_column="absent")
