"""Part A: the complete workflow, classification and regression.

Each test starts from an uploaded CSV, profiles it through the same store the web
application uses, and then drives the real graph and the real engine to a report.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from conftest import ScriptedCaller, plan_payload, reflection_payload, requirement_payload
from neuralpilot import config
from neuralpilot.engine import persistence
from neuralpilot.memory.store import ExperimentRepository
from neuralpilot.web.datasets import DatasetStore

CLASSIFICATION_METRICS = {
    "accuracy",
    "balanced_accuracy",
    "f1_weighted",
    "f1_macro",
    "roc_auc",
}


def _upload(store: DatasetStore, path: Path, name: str) -> dict:
    return store.save(name, io.BytesIO(path.read_bytes()))


def test_classification_from_upload_to_report(tmp_path, classification_dataset):
    store = DatasetStore(tmp_path / "uploads")
    record = _upload(store, classification_dataset, "customers.csv")

    # --- CSV upload and dataset profiling (the web path) ---
    assert record["name"] == "customers.csv"
    assert record["summary"]["n_rows"] == 120
    assert record["summary"]["n_cols"] == 4
    roles = {column["name"]: column["role"] for column in record["columns"]}
    assert roles["age"] == "numeric"
    assert roles["city"] == "categorical"
    assert any(
        candidate["column"] == "churn" for candidate in record["target_suggestions"]
    )
    assert record["quality"]["issues"] is not None

    # --- Requirement, planning, verification, execution, evaluation, decision ---
    caller = ScriptedCaller(
        requirement=requirement_payload(target="churn", problem_type="classification"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    from neuralpilot.graph.context import RunContext
    from neuralpilot.orchestrator import Orchestrator

    orchestrator = Orchestrator(
        context=RunContext(llm=caller),
        checkpointer_path=config.GRAPH_DB_PATH,
    )
    try:
        created = orchestrator.create_run(
            record["path"], "predict which customers will churn", max_iterations=3
        )
        state = orchestrator.run_to_completion(created["run_id"])
    finally:
        orchestrator.close()

    run_id = created["run_id"]
    assert state["status"] == "finalized"
    assert state["dataset_fingerprint"]
    assert state["load_report"]["n_rows"] == 120
    assert "issues" in state["data_quality"]
    assert "leakage_suspects" in state["data_quality"]
    assert state["requirement"].target_column == "churn"
    assert state["requirement"].problem_type == "classification"
    assert state["plan"] is not None
    assert state["plan_signature"]
    assert state["verification_warnings"] is not None
    assert len(state["iteration_logs"]) == 2
    assert [log.decision for log in state["iteration_logs"]] == ["replan", "accept"]
    assert len(state["attempts"]) == 2
    assert state["attempts"][0].primary_metric in CLASSIFICATION_METRICS
    assert state["decision"].decision == "accept"
    assert {item["agent"] for item in state["agent_decisions"]} >= {
        "requirement",
        "planning",
        "reflection",
        "decision",
    }

    # --- Final report ---
    report = state["final_report"]
    assert report["run_id"] == run_id
    assert report["target_column"] == "churn"
    assert report["problem_type"] == "classification"
    assert report["primary_metric"] in CLASSIFICATION_METRICS
    assert report["holdout_metrics"][report["primary_metric"]] is not None
    assert report["cv_metrics"][report["primary_metric"]]["mean"] is not None
    assert isinstance(report["composite_score"], float)
    assert report["feasible"] is True
    assert report["acceptable"] is True
    assert report["final_decision"] == "accept"
    assert report["constraint_weights"]["accuracy"] > 0
    assert report["best_plan"]["model_family"] == report["model_family"]
    assert report["run_history"] and report["attempt_count"] == 2
    assert report["reproducibility"]["seed"] == config.SEED
    assert report["data"]["n_rows"] == 120

    # --- Model artifact ---
    model_path = Path(report["model_path"])
    assert model_path.is_file()
    assert model_path.name == f"{run_id}.joblib"
    bundle = persistence.load_model(model_path)
    assert bundle.run_id.startswith(f"{run_id}-i")
    assert bundle.problem_type == "classification"
    assert bundle.target_column == "churn"
    assert bundle.class_labels == ["0", "1"]
    features = pd.read_csv(classification_dataset)[bundle.feature_columns].head(5)
    predictions = bundle.pipeline.predict(features)
    assert len(predictions) == 5

    # --- Experiment and report persistence ---
    repository = ExperimentRepository()
    stored = repository.get(run_id)
    assert stored is not None
    assert stored.run_id == run_id
    assert stored.final_decision == "accept"
    assert stored.model_family == report["model_family"]
    assert stored.model_path == report["model_path"]
    assert len(repository.iterations(run_id)) == len(state["iteration_logs"])

    report_file = Path(config.REPORTS_DIR) / f"{run_id}.json"
    assert report_file.is_file()
    persisted = json.loads(report_file.read_text(encoding="utf-8"))
    assert persisted["run_id"] == run_id
    assert persisted["model_family"] == report["model_family"]


def test_regression_from_upload_to_report(tmp_path, regression_dataset):
    store = DatasetStore(tmp_path / "uploads")
    record = _upload(store, regression_dataset, "yield.csv")
    assert record["summary"]["n_rows"] == 160
    assert any(
        candidate["column"] == "yield_kg" for candidate in record["target_suggestions"]
    )

    completed_trials: list[int] = []

    def recording_executor(frame, plan, *, problem_type, target_column, settings):
        from neuralpilot.engine.runner import run_plan

        outcome = run_plan(
            frame,
            plan,
            problem_type=problem_type,
            target_column=target_column,
            settings=settings,
        )
        completed_trials.append(int(outcome.attempt.n_trials_completed))
        return outcome

    caller = ScriptedCaller(
        requirement=requirement_payload(
            target="yield_kg", problem_type="regression", metric="r2"
        ),
        plans=[
            plan_payload(model="RandomForest", tuning="OptunaRandom", trials=2),
            plan_payload(model="LinearModel"),
        ],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    from neuralpilot.graph.context import RunContext
    from neuralpilot.orchestrator import Orchestrator

    orchestrator = Orchestrator(
        context=RunContext(llm=caller, executor=recording_executor),
        checkpointer_path=config.GRAPH_DB_PATH,
    )
    try:
        created = orchestrator.create_run(
            record["path"], "predict crop yield in kilograms", max_iterations=3
        )
        state = orchestrator.run_to_completion(created["run_id"])
    finally:
        orchestrator.close()

    assert state["status"] == "finalized"
    assert state["requirement"].problem_type == "regression"
    assert len(state["attempts"]) == 2
    assert state["attempts"][0].primary_metric == "r2"
    assert completed_trials and completed_trials[0] == 2

    report = state["final_report"]
    assert report["problem_type"] == "regression"
    assert report["primary_metric"] == "r2"
    assert "rmse" in report["holdout_metrics"]
    assert report["holdout_metrics"]["r2"] is not None
    assert report["final_decision"] in ("accept", "stop")
    assert report["run_history"]

    bundle = persistence.load_model(report["model_path"])
    assert bundle.problem_type == "regression"
    assert bundle.target_column == "yield_kg"
    features = pd.read_csv(regression_dataset)[bundle.feature_columns].head(4)
    predictions = bundle.pipeline.predict(features)
    assert len(predictions) == 4
