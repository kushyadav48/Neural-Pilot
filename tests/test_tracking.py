"""MLflow tracking: parent/child runs, params, metrics, artifacts, failures."""

from __future__ import annotations

import pytest

from neuralpilot import tracking

pytest.importorskip("mlflow")


def _tracker(tmp_path, **overrides) -> tracking.ExperimentTracker:
    values = {
        "enabled": True,
        "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
        "experiment": "neuralpilot-test",
        "artifact_root": tmp_path / "mlartifacts",
    }
    values.update(overrides)
    return tracking.ExperimentTracker(**values)


def _client(tracker: tracking.ExperimentTracker):
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=tracker.tracking_uri)


def test_parent_and_candidate_runs_track_params_metrics_and_artifacts(tmp_path):
    tracker = _tracker(tmp_path)
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"fitted model")

    parent = tracker.start_run(
        "run-1",
        params={"n_rows": 100, "plan": {"model_family": "LinearModel"}},
        artifacts=[artifact],
    )
    assert parent is not None
    assert tracker.log_metrics(parent, {"composite_score": 0.8, "nan": float("nan")})
    candidate = tracker.start_candidate(
        parent,
        name="candidate-1",
        params={"model_family": "LinearModel"},
        metrics={"cv_mean": 0.79},
    )
    assert candidate is not None
    assert tracker.finish(candidate) and tracker.finish(parent)

    client = _client(tracker)
    run = client.get_run(parent)
    assert run.data.params["n_rows"] == "100"
    assert run.data.params["plan"] == '{"model_family": "LinearModel"}'
    assert run.data.metrics["composite_score"] == pytest.approx(0.8)
    assert "nan" not in run.data.metrics
    assert [item.path for item in client.list_artifacts(parent)] == ["model.joblib"]

    children = client.search_runs(
        [run.info.experiment_id],
        filter_string=f'tags."mlflow.parentRunId" = "{parent}"',
    )
    assert [child.info.run_id for child in children] == [candidate]
    assert children[0].data.metrics["cv_mean"] == pytest.approx(0.79)
    assert tracker.failures == []


def test_tracking_errors_are_recorded_but_never_raised(tmp_path, monkeypatch):
    tracker = _tracker(tmp_path)

    def unavailable():
        raise RuntimeError("tracking store unavailable")

    monkeypatch.setattr(tracker, "_mlflow_client", unavailable)

    assert tracker.start_run("run-1") is None
    assert tracker.start_candidate(None, name="candidate-1") is None
    assert tracker.log_params("run-1", {"a": 1}) is False
    assert tracker.log_metrics("run-1", {"score": 1.0}) is False
    assert tracker.log_artifact("run-1", tmp_path / "absent.joblib") is False
    assert tracker.finish("run-1") is False

    assert [failure["operation"] for failure in tracker.failures] == [
        "start_run",
        "start_candidate",
        "log_params",
        "log_metrics",
        "log_artifact",
        "finish",
    ]
    assert all("unavailable" in failure["error"] for failure in tracker.failures)


def test_disabled_tracking_is_a_no_op(tmp_path):
    tracker = tracking.ExperimentTracker(enabled=False, tracking_uri="sqlite:///unused.db")

    assert tracker.start_run("run-1") is None
    assert tracker.start_candidate("parent", name="candidate") is None
    assert tracker.log_params("run-1", {"a": 1}) is False
    assert tracker.finish(None) is False
    assert tracker.failures == []
