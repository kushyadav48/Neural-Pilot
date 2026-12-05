"""Model persistence: atomic joblib bundles under runs/models/<run_id>.joblib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from neuralpilot import config
from neuralpilot.engine import persistence
from neuralpilot.errors import ExecutionError


def _fitted_pipeline():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(60, 2))
    target = (features[:, 0] + features[:, 1] > 0).astype(int)
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    pipeline.fit(features, target)
    return pipeline, features


def _bundle(**overrides):
    pipeline, _ = _fitted_pipeline()
    values = {
        "pipeline": pipeline,
        "run_id": "run-123",
        "problem_type": "classification",
        "target_column": "converted",
        "feature_columns": ["a", "b"],
        "primary_metric": "f1_weighted",
        "metrics": {"f1_weighted": 0.81},
        "model_family": "LinearModel",
        "best_params": {"fit_intercept": True},
        "class_labels": ["no", "yes"],
        "device": {"xgboost_device": "cpu"},
        "seed": 42,
        "metadata": {"source": "test"},
    }
    values.update(overrides)
    return persistence.ModelBundle(**values)


def test_model_path_is_runs_models_run_id_joblib():
    path = persistence.model_path("abc-123")

    assert path == Path(config.MODELS_DIR) / "abc-123.joblib"


def test_round_trip_preserves_predictions_and_metadata():
    bundle = _bundle()
    _, features = _fitted_pipeline()
    saved = persistence.save_model(bundle)

    assert Path(saved.path).exists()
    assert Path(saved.path).name == "run-123.joblib"
    assert saved.bytes > 0

    loaded = persistence.load_model(saved.path)
    assert loaded.feature_columns == ["a", "b"]
    assert loaded.class_labels == ["no", "yes"]
    assert loaded.metrics == {"f1_weighted": 0.81}
    assert loaded.metadata == {"source": "test"}
    assert np.array_equal(loaded.pipeline.predict(features), bundle.pipeline.predict(features))


def test_save_creates_the_models_directory(tmp_path):
    target_dir = tmp_path / "nested" / "models"
    bundle = _bundle(run_id="run-nested")

    saved = persistence.save_model(bundle, models_dir=target_dir)

    assert Path(saved.path).parent == target_dir
    assert (target_dir / "run-nested.joblib").exists()


def test_unsafe_run_id_is_rejected():
    with pytest.raises(ExecutionError, match="cannot be used as a model filename"):
        persistence.model_path("../escape")


def test_loading_a_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(ExecutionError, match="does not exist"):
        persistence.load_model(tmp_path / "absent.joblib")


def test_serialized_size_reports_bytes():
    bundle = _bundle()

    assert persistence.serialized_size(bundle) > 0
