"""Part C: reliability — determinism, leakage, persistence, recovery and safety."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ScriptedCaller, plan_payload, reflection_payload, requirement_payload
from neuralpilot import config
from neuralpilot.engine import persistence, preprocessing, runner
from neuralpilot.memory.store import ExperimentRepository
from neuralpilot.schemas import PlanSpec, PreprocessingStep, TuningStrategy
from neuralpilot.web.datasets import DatasetNotFoundError, DatasetStore


def _classification_caller() -> ScriptedCaller:
    return ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )


# --- Determinism ---------------------------------------------------------------------


def test_two_workflow_runs_with_the_same_inputs_are_deterministic(
    run_workflow, classification_dataset
):
    _first_orchestrator, _caller, first = run_workflow(
        dataset=classification_dataset,
        caller=_classification_caller(),
        max_iterations=3,
    )
    _second_orchestrator, _caller, second = run_workflow(
        dataset=classification_dataset,
        caller=_classification_caller(),
        max_iterations=3,
    )

    assert first["status"] == second["status"] == "finalized"
    assert first["plan_signature"] == second["plan_signature"]
    assert first["final_report"]["best_signature"] == second["final_report"]["best_signature"]
    assert first["final_report"]["model_family"] == second["final_report"]["model_family"]
    assert first["final_report"]["holdout_metrics"] == pytest.approx(
        second["final_report"]["holdout_metrics"], abs=1e-12
    )
    for metric, summary in first["final_report"]["cv_metrics"].items():
        other = second["final_report"]["cv_metrics"][metric]
        assert summary == pytest.approx(other, abs=1e-12)
    for left, right in zip(first["attempts"], second["attempts"], strict=True):
        assert left.signature == right.signature
        assert left.cv_mean == pytest.approx(right.cv_mean, abs=1e-12)


# --- Leakage --------------------------------------------------------------------------


def test_a_target_copy_is_dropped_and_never_reaches_the_model(
    run_workflow, leaky_dataset
):
    caller = ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=leaky_dataset, caller=caller, max_iterations=3
    )

    assert state["status"] == "finalized"
    assert "churn_after_call" in state["drop_columns"]
    leakage = [
        issue
        for issue in state["data_quality"]["issues"]
        if issue["code"] == "target_leakage"
    ]
    assert leakage
    assert "churn_after_call" in leakage[0]["columns"]

    bundle = persistence.load_model(state["final_report"]["model_path"])
    assert "churn_after_call" not in bundle.feature_columns
    assert bundle.metadata["dropped_columns"]["churn_after_call"]


def test_the_holdout_is_disjoint_and_preprocessing_is_fit_on_training_rows(
    classification_dataset,
):
    frame = pd.read_csv(classification_dataset)
    plan = PlanSpec(
        preprocessing=[
            PreprocessingStep(category="encoder", component="OneHotEncoder"),
            PreprocessingStep(category="scaler", component="StandardScaler"),
        ],
        model_family="LinearModel",
        tuning=TuningStrategy(component="NoTuning", n_trials=0),
    )
    outcome = runner.run_plan(
        frame,
        plan,
        problem_type="classification",
        target_column="churn",
        settings=runner.ExecutionConfig(
            run_id="run-leakage", prefer_gpu=False, explain=False, save_model=False
        ),
    )

    split = outcome.split
    assert split.integrity["overlap"] == 0
    assert set(split.train_index.tolist()).isdisjoint(split.test_index.tolist())
    # Every CV fold is drawn from the training rows only.
    for fold_train, fold_val in split.cv_folds:
        assert max(fold_train.max(), fold_val.max()) < len(split.train_index)
        assert set(fold_train.tolist()).isdisjoint(fold_val.tolist())
    # A scaler fitted on the holdout would carry the full-data mean instead.
    features = preprocessing.transform_columns(
        outcome.dataset.features, datetime_columns=outcome.dataset.datetime_columns
    ).frame
    train_rows = features.iloc[split.train_index]
    scaler = outcome.pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    fitted_mean = float(scaler.named_steps["scale"].mean_[0])
    assert fitted_mean == pytest.approx(float(train_rows["age"].mean()), abs=1e-9)
    assert abs(fitted_mean - float(features["age"].mean())) > 1e-9
    # A model that knew the holdout would score perfectly on it.
    assert outcome.holdout_metrics["accuracy"] < 1.0


# --- Persistence and recovery ----------------------------------------------------------


def test_experiment_rows_and_the_final_report_survive_the_run(
    run_workflow, classification_dataset
):
    _orchestrator, _caller, state = run_workflow(
        dataset=classification_dataset,
        caller=_classification_caller(),
        max_iterations=3,
    )
    run_id = state["run_id"]
    repository = ExperimentRepository()

    stored = repository.get(run_id)
    assert stored is not None
    assert stored.dataset_fingerprint == state["dataset_fingerprint"]
    assert stored.meta_features["n_rows"] == 120
    assert stored.plan["model_family"] == state["final_report"]["model_family"]
    assert stored.metrics == pytest.approx(
        state["final_report"]["holdout_metrics"], abs=1e-12
    )
    iterations = repository.iterations(run_id)
    assert len(iterations) == len(state["iteration_logs"])
    assert [row.decision for row in iterations] == ["replan", "accept"]

    report_path = Path(config.REPORTS_DIR) / f"{run_id}.json"
    assert report_path.is_file()
    assert report_path.stat().st_size > 500


def test_the_saved_model_is_a_complete_and_reusable_bundle(
    run_workflow, classification_dataset
):
    _orchestrator, _caller, state = run_workflow(
        dataset=classification_dataset,
        caller=_classification_caller(),
        max_iterations=3,
    )
    path = state["final_report"]["model_path"]
    bundle = persistence.load_model(path)

    assert bundle.run_id.startswith(f"{state['run_id']}-i")
    assert bundle.target_column == "churn"
    assert bundle.primary_metric == state["final_report"]["primary_metric"]
    assert bundle.metrics == pytest.approx(
        state["final_report"]["holdout_metrics"], abs=1e-12
    )
    assert bundle.metadata["split"]["integrity"]["overlap"] == 0
    assert bundle.seed == config.SEED

    features = pd.read_csv(classification_dataset)[bundle.feature_columns].head(10)
    first = bundle.pipeline.predict(features)
    again = persistence.load_model(path).pipeline.predict(features)
    assert np.array_equal(first, again)


def test_a_paused_run_recovers_in_a_new_orchestrator(make_orchestrator, classification_dataset):
    paused_caller = ScriptedCaller(
        requirement=requirement_payload(target="churn", confidence=0.2)
    )
    first = make_orchestrator(caller=paused_caller)
    created = first.create_run(classification_dataset, "predict churn", max_iterations=3)
    paused = first.run_to_completion(created["run_id"])
    assert paused["status"] == "awaiting_clarification"
    first.close()

    # The checkpoint database holds the paused thread, not just memory.
    with sqlite3.connect(str(config.GRAPH_DB_PATH)) as connection:
        count = connection.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
    assert count > 0

    resumed_caller = ScriptedCaller(
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    second = make_orchestrator(caller=resumed_caller)
    assert second.get_state(created["run_id"])["status"] == "awaiting_clarification"

    final = second.apply_clarification(created["run_id"], "churn")

    assert final["status"] == "finalized"
    assert final["clarification_rounds"] == 1
    assert len(final["iteration_logs"]) == 2
    assert resumed_caller.calls == [
        "PlanSpec",
        "ReflectionOutput",
        "PlanSpec",
        "ReflectionOutput",
    ]
    # A finished run is idempotent: asking again changes nothing and calls nobody.
    before = list(resumed_caller.calls)
    again = second.run_to_completion(created["run_id"])
    assert again["final_report"] == final["final_report"]
    assert resumed_caller.calls == before


# --- Secure file handling and API validation -------------------------------------------


def test_uploaded_file_names_cannot_escape_the_dataset_directory(
    tmp_path, classification_dataset
):
    uploads = tmp_path / "uploads"
    store = DatasetStore(uploads)

    record = store.save(
        "../../evil name.csv", io.BytesIO(classification_dataset.read_bytes())
    )

    assert record["name"] == "evil name.csv"
    stored = Path(record["path"])
    assert stored.is_file()
    assert stored.parent.parent == uploads
    assert stored.name == "evil name.csv"
    assert ".." not in stored.parts

    with pytest.raises(DatasetNotFoundError):
        store.get("../../etc/passwd")


def test_the_api_rejects_malformed_requests(web_client, web_dataset_path):
    client, _manager = web_client()

    uploaded = client.post(
        "/api/datasets",
        files={"file": ("churn.csv", web_dataset_path.read_bytes(), "text/csv")},
    )
    assert uploaded.status_code == 201
    body = uploaded.json()
    assert {"dataset_id", "name", "summary", "columns"} <= set(body)
    # The server's filesystem layout is never part of the response.
    assert "path" not in body
    fetched = client.get(f"/api/datasets/{body['dataset_id']}").json()
    assert "path" not in fetched

    short_id = client.post(
        "/api/runs", json={"dataset_id": "abc", "goal": "predict churn"}
    )
    assert short_id.status_code == 422
    assert short_id.json()["error"]["code"] == "invalid_request"

    traversal = client.post(
        "/api/runs", json={"dataset_id": "../../../etc/passwd", "goal": "predict churn"}
    )
    assert traversal.status_code == 422

    unknown_dataset = client.post(
        "/api/runs", json={"dataset_id": "0" * 32, "goal": "predict churn"}
    )
    assert unknown_dataset.status_code == 404
    assert unknown_dataset.json()["error"]["code"] == "dataset_not_found"

    bad_id = client.get("/api/runs/bad!id")
    assert bad_id.status_code == 400
    assert bad_id.json()["error"]["code"] == "invalid_run_id"

    not_json = client.post(
        "/api/runs", content=b"not json", headers={"content-type": "application/json"}
    )
    assert not_json.status_code == 422

    missing_run = client.post("/api/runs/np-does-not-exist/clarify", json={"answer": "x"})
    assert missing_run.status_code == 404
    assert missing_run.json()["error"]["code"] == "run_not_found"

    missing_model = client.get("/api/runs/np-does-not-exist/model")
    assert missing_model.status_code == 404
