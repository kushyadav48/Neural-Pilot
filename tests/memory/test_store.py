"""SQLite experiment store: run rows, iteration rows and retrieval API."""

from __future__ import annotations

import pytest

from neuralpilot.memory import migrations
from neuralpilot.memory.store import ExperimentRecord, ExperimentRepository
from neuralpilot.schemas import IterationLog


def _meta(
    n_rows: int = 1000,
    n_cols: int = 8,
    n_classes: int = 2,
    missing_pct: float = 0.5,
    categorical_ratio: float = 0.25,
) -> dict:
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_classes": n_classes,
        "missing_pct": missing_pct,
        "categorical_ratio": categorical_ratio,
    }


def _record(run_id: str = "run-1", **overrides) -> ExperimentRecord:
    values = {
        "run_id": run_id,
        "dataset_name": "churn.csv",
        "meta_features": _meta(),
        "created_at": "2024-01-01T00:00:00+00:00",
        "dataset_fingerprint": "sha256:abc",
        "plan": {"model_family": "LinearModel", "preprocessing": ["StandardScaler"]},
        "model_family": "LinearModel",
        "model_config": {"model__fit_intercept": True},
        "metrics": {"f1_weighted": 0.82},
        "cv_metrics": {"f1_weighted": {"mean": 0.8, "std": 0.01}},
        "composite_score": 0.8,
        "accuracy_norm": 0.82,
        "latency_norm": 0.25,
        "interp_norm": 1.0,
        "primary_metric": "f1_weighted",
        "latency_ms_per_1k": 25.0,
        "weakest_block": "hyperparameters",
        "final_decision": "accept",
        "decision_rationale": "best feasible attempt",
        "feasible": True,
        "constraint_results": [{"name": "min_primary_metric", "passed": True}],
        "model_path": "runs/models/run-1.joblib",
    }
    values.update(overrides)
    return ExperimentRecord(**values)


def _log(iteration: int = 1, **overrides) -> IterationLog:
    values = {
        "iteration": iteration,
        "plan_summary": {"model_family": "LinearModel"},
        "composite_score": 0.8,
        "accuracy_norm": 0.82,
        "latency_norm": 0.25,
        "interp_norm": 1.0,
        "weakest_block": "hyperparameters",
        "decision": "refine",
        "decision_rationale": "re-tune",
        "signature": f"sig-{iteration}",
        "primary_metric": "f1_weighted",
        "cv_mean": 0.8,
        "cv_std": 0.01,
        "latency_ms_per_1k": 25.0,
        "candidates": [{"source": "planner"}],
    }
    values.update(overrides)
    return IterationLog(**values)


def test_save_and_get_round_trip(tmp_path):
    repository = ExperimentRepository(tmp_path / "experiments.sqlite3")
    record = _record()

    repository.save(record)
    stored = repository.get("run-1")

    assert stored == record
    assert stored.vector() == [1000.0, 8.0, 2.0, 0.5, 0.25]


def test_iterations_are_stored_in_order_and_updated_in_place(tmp_path):
    repository = ExperimentRepository(tmp_path / "experiments.sqlite3")
    repository.save(_record())

    repository.record_iteration("run-1", _log(3))
    repository.record_iteration("run-1", _log(1))
    repository.record_iteration("run-1", _log(3, decision="accept"))
    logs = repository.iterations("run-1")

    assert [log.iteration for log in logs] == [1, 3]
    assert logs[1].decision == "accept"
    assert logs[1].candidates == [{"source": "planner"}]


def test_the_store_survives_a_new_repository_instance(tmp_path):
    path = tmp_path / "experiments.sqlite3"
    ExperimentRepository(path).save(_record())
    ExperimentRepository(path).save(_record("run-2", created_at="2024-01-02T00:00:00+00:00"))

    reopened = ExperimentRepository(path)

    assert reopened.initialize() == migrations.SCHEMA_VERSION
    assert reopened.get("run-1") is not None
    assert [record.run_id for record in reopened.records()] == ["run-2", "run-1"]


def test_unknown_run_and_empty_store_return_empty_results(tmp_path):
    repository = ExperimentRepository(tmp_path / "experiments.sqlite3")

    assert repository.get("missing") is None
    assert repository.records() == []
    assert repository.records(limit=0) == []
    assert repository.iterations("missing") == []
    assert repository.attempts("missing") == []


def test_repository_re_exports_and_retrieves_similar_runs(tmp_path):
    from neuralpilot import repository as public

    path = tmp_path / "experiments.sqlite3"
    assert public.ExperimentRepository is ExperimentRepository
    public.ExperimentRepository(path).save(
        _record("run-near", meta_features=_meta(n_rows=1000))
    )
    public.ExperimentRepository(path).save(
        _record("run-far", meta_features=_meta(n_rows=20))
    )

    hits = public.retrieve_similar_experiments(_meta(n_rows=950), k=1, path=path)

    assert [hit["run_id"] for hit in hits] == ["run-near"]
    assert public.retrieve_similar_experiments(_meta(n_rows=950), k=0, path=path) == []


def test_attempts_build_the_summaries_the_pareto_front_reads(tmp_path):
    repository = ExperimentRepository(tmp_path / "experiments.sqlite3")
    repository.save(_record())
    repository.record_iteration("run-1", _log(iteration=2))

    attempts = repository.attempts("run-1")

    assert len(attempts) == 1
    assert attempts[0].signature == "sig-2"
    assert attempts[0].cv_mean == pytest.approx(0.8)
    assert attempts[0].latency_ms_per_1k == pytest.approx(25.0)
