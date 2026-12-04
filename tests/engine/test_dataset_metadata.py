"""The assembled agent-facing metadata object.

The central contract: it carries every finding the agents need and none of the
dataset's raw rows or cell values.
"""

import json

import pytest

from neuralpilot.engine.dataset_metadata import build_dataset_metadata
from neuralpilot.engine.loader import load_csv


def metadata_for(tmp_path, frame, name="dataset.csv", **kwargs):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return build_dataset_metadata(load_csv(path), **kwargs)


def test_classification_metadata_aggregates_every_analysis(tmp_path, classification_frame):
    metadata = metadata_for(
        tmp_path, classification_frame, objective="predict customer churn"
    )

    assert metadata.schema_version == 1
    assert (metadata.n_rows, metadata.n_cols) == (200, 6)
    assert metadata.meta_features.vector == pytest.approx([200.0, 6.0, 2.0, 0.0, 0.5])
    assert metadata.meta_features.n_classes == 2
    assert metadata.numerical_columns == ["age", "monthly_charges"]
    assert metadata.identifier_columns == ["customer_id"]
    assert metadata.datetime_columns == ["signup_date"]
    assert metadata.target.primary_candidate == "churn"
    assert metadata.target.is_confident is True
    assert metadata.quality.target_column == "churn"
    assert metadata.fingerprint and metadata.encoding == "utf-8"
    assert metadata.delimiter == ","


def test_the_preliminary_target_is_recorded_as_an_assumption(
    tmp_path, classification_frame
):
    metadata = metadata_for(tmp_path, classification_frame)
    assert any("preliminary target" in line for line in metadata.assumptions)
    assert any("Requirement Understanding Agent" in line for line in metadata.assumptions)


def test_an_explicit_target_is_used_without_the_preliminary_note(
    tmp_path, classification_frame
):
    metadata = metadata_for(tmp_path, classification_frame, target_column="churn")
    assert metadata.quality.target_column == "churn"
    assert not any("preliminary target" in line for line in metadata.assumptions)


def test_regression_metadata_reports_the_numeric_target(tmp_path, regression_frame):
    metadata = metadata_for(
        tmp_path, regression_frame, objective="estimate the price of a building"
    )

    assert metadata.meta_features.n_classes == 300
    assert metadata.meta_features.categorical_ratio == pytest.approx(0.25)
    assert metadata.target.primary_candidate == "price"
    assert metadata.target.candidates[0].problem_type_hint == "regression"


def test_the_payload_is_json_and_contains_no_raw_values(tmp_path, classification_frame):
    metadata = metadata_for(tmp_path, classification_frame, objective="predict churn")
    payload = metadata.agent_payload()
    text = json.dumps(payload)

    assert payload["columns"][0]["name"] == "customer_id"
    assert "rows" not in payload
    for value in classification_frame["customer_id"].head(10):
        assert value not in text
    assert "month-to-month" not in text
    assert "2024-01-01" not in text
    assert payload["meta_features"]["vector"] == [200.0, 6.0, 2.0, 0.0, 0.5]


def test_assumptions_and_warnings_are_recorded(tmp_path, missing_frame):
    metadata = metadata_for(tmp_path, missing_frame, objective="predict churn")

    assert metadata.assumptions
    assert any("missing" in issue.message for issue in metadata.quality.issues)
    assert metadata.quality.missing_columns
    assert all(column.missing_pct >= 0 for column in metadata.quality.missing_columns)


def test_small_datasets_carry_a_warning(tmp_path):
    import pandas as pd

    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
    metadata = metadata_for(tmp_path, frame)
    assert any("small" in warning for warning in metadata.warnings)
