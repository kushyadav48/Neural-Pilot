"""The web API: uploads, runs, clarification, progress, report and download."""

from __future__ import annotations

import re
import time

import pytest
from web_helpers import (
    ScriptedCaller,
    plan_payload,
    reflection_payload,
    requirement_payload,
    upload_dataset,
    wait_for,
)

from neuralpilot import config
from neuralpilot.engine.runner import run_plan


def _accepted_caller() -> ScriptedCaller:
    return ScriptedCaller(
        requirement=requirement_payload(),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )


def _create(client, dataset_id: str, **overrides):
    payload = {
        "dataset_id": dataset_id,
        "goal": "predict which customers will churn",
        "budget_s": 900,
        "max_iterations": 3,
        **overrides,
    }
    return client.post("/api/runs", json=payload)


# --- Pages, configuration and assets ----------------------------------------


def test_home_page_and_runtime_config(web_client):
    client, _manager = web_client()

    home = client.get("/")
    assert home.status_code == 200
    assert "Neural Pilot" in home.text
    assert "__ASSET_VERSION__" not in home.text

    match = re.search(r"/assets/([A-Za-z0-9]+)/css/app.css", home.text)
    assert match, "the page must reference a content-versioned stylesheet"
    version = match.group(1)
    asset = client.get(f"/assets/{version}/css/app.css")
    assert asset.status_code == 200
    assert "immutable" in asset.headers["cache-control"]
    assert "text/css" in asset.headers["content-type"]
    assert client.get("/assets/stale/css/app.css").status_code == 404

    module = client.get(f"/assets/{version}/js/app.js")
    assert module.status_code == 200

    runtime = client.get("/api/config").json()
    assert runtime["iterations"]["min"] == config.MAX_ITERATIONS_MIN
    assert runtime["iterations"]["max"] == config.MAX_ITERATIONS_MAX
    assert runtime["budget"]["min_s"] == config.RUN_BUDGET_MIN_S
    assert runtime["model"]
    assert runtime["limits"]["max_rows"] == config.MAX_ROWS


# --- Dataset upload and validation ------------------------------------------


def test_dataset_upload_returns_validated_information(web_client, web_dataset_path):
    client, _manager = web_client()

    record = upload_dataset(client, web_dataset_path)

    assert re.fullmatch(r"[a-f0-9]{32}", record["dataset_id"])
    assert record["name"] == "churn.csv"
    assert record["summary"]["n_rows"] == 120
    assert record["summary"]["n_cols"] == 4
    assert [column["name"] for column in record["columns"]] == [
        "age",
        "income",
        "city",
        "churn",
    ]
    assert all(column["role"] for column in record["columns"])
    assert any(
        candidate["column"] == "churn" for candidate in record["target_suggestions"]
    )

    fetched = client.get(f"/api/datasets/{record['dataset_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["dataset_id"] == record["dataset_id"]


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("notes.txt", b"age,churn\n1,0\n"),
        ("empty.csv", b""),
        ("duplicate_headers.csv", b"age,age\n1,2\n"),
        ("ragged.csv", b"age,churn\n1,0,9\n"),
    ],
)
def test_dataset_upload_rejects_invalid_files(web_client, filename, content):
    client, _manager = web_client()
    response = client.post(
        "/api/datasets", files={"file": (filename, content, "text/csv")}
    )
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "dataset_load_error"
    assert response.json()["error"]["message"]


def test_unknown_dataset_is_a_404(web_client):
    client, _manager = web_client()
    response = client.get(f"/api/datasets/{'0' * 32}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "dataset_not_found"


# --- Run creation and validation --------------------------------------------


def test_run_creation_needs_a_known_dataset(web_client):
    client, _manager = web_client()
    response = _create(client, "0" * 32)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "dataset_not_found"


def test_run_limits_are_validated(web_client, web_dataset_path):
    client, _manager = web_client()
    record = upload_dataset(client, web_dataset_path)

    too_short = _create(client, record["dataset_id"], budget_s=60)
    assert too_short.status_code == 400
    assert too_short.json()["error"]["code"] == "invalid_budget"

    too_many = _create(client, record["dataset_id"], max_iterations=99)
    assert too_many.status_code == 400
    assert too_many.json()["error"]["code"] == "invalid_iterations"

    no_goal = _create(client, record["dataset_id"], goal="hi")
    assert no_goal.status_code == 422
    assert no_goal.json()["error"]["code"] == "invalid_request"


def test_unknown_run_is_a_404(web_client):
    client, _manager = web_client()
    response = client.get("/api/runs/np-missing-run")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "run_not_found"


# --- A complete run ---------------------------------------------------------


def test_a_run_reports_progress_history_report_and_model(web_client, web_dataset_path):
    client, manager = web_client(caller=_accepted_caller())
    record = upload_dataset(client, web_dataset_path)

    started = _create(client, record["dataset_id"])
    assert started.status_code == 201, started.text
    run_id = started.json()["run"]["id"]
    assert run_id.startswith("np-")
    assert started.json()["run"]["status"] in ("running", "finalized")

    state = wait_for(manager, run_id)
    assert state["status"] == "finalized"

    status = client.get(f"/api/runs/{run_id}").json()
    assert status["run"]["status"] == "finalized"
    assert status["run"]["dataset_name"] == "churn.csv"
    assert status["progress"]["percent"] == 100
    assert status["progress"]["phase"] == "Complete"
    assert status["requirement"]["target_column"] == "churn"
    assert status["requirement"]["problem_type"] == "classification"
    assert status["report_available"] is True
    assert status["model_available"] is True
    assert status["iterations"]
    assert status["activity"]
    assert status["metrics"]["holdout"]

    progress = client.get(f"/api/runs/{run_id}/progress").json()
    assert progress["status"] == "finalized"
    assert progress["progress"]["percent"] == 100

    activity = client.get(f"/api/runs/{run_id}/activity").json()
    assert activity["count"] == len(activity["activity"])
    assert any(item["title"] == "Run finalized" for item in activity["activity"])
    assert not any(item["kind"] == "error" for item in activity["activity"])

    runs = client.get("/api/runs").json()
    listed = next(item for item in runs["runs"] if item["run_id"] == run_id)
    assert listed["status"] == "finalized"
    assert listed["dataset_name"] == "churn.csv"
    assert listed["model_family"] in {"LinearModel", "DecisionTree"}

    report_response = client.get(f"/api/runs/{run_id}/report")
    assert report_response.status_code == 200
    body = report_response.json()
    report = body["report"]
    assert report["run_id"] == run_id
    assert report["target_column"] == "churn"
    assert report["problem_type"] == "classification"
    assert report["model_family"] in {"LinearModel", "DecisionTree"}
    assert report["primary_metric"] in {
        "accuracy",
        "balanced_accuracy",
        "f1_weighted",
        "f1_macro",
        "roc_auc",
    }
    assert report["holdout_metrics"][report["primary_metric"]] is not None
    # The composite score is a measured weighted sum; a latency above the fixed
    # reference can push it below zero, so it is reported, not clamped.
    assert isinstance(report["composite_score"], float)
    assert report["holdout_metrics"]
    assert report["best_plan"]["model_family"] == report["model_family"]
    assert report["run_history"]
    assert report["reproducibility"]["seed"] == config.SEED
    assert body["meta"]["duration_s"] is not None
    assert body["meta"]["duration_s"] >= 0

    model = client.get(f"/api/runs/{run_id}/model")
    assert model.status_code == 200
    assert "attachment" in model.headers["content-disposition"]
    assert run_id in model.headers["content-disposition"]
    assert len(model.content) > 500


def test_progress_and_activity_update_while_a_run_executes(web_client, web_dataset_path):
    def slow_executor(frame, plan, *, problem_type, target_column, settings):
        time.sleep(0.5)
        return run_plan(
            frame,
            plan,
            problem_type=problem_type,
            target_column=target_column,
            settings=settings,
        )

    client, manager = web_client(caller=_accepted_caller(), executor=slow_executor)
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]

    observed = None
    for _ in range(60):
        progress = client.get(f"/api/runs/{run_id}/progress").json()
        if progress["status"] == "running":
            observed = progress
            break
        if progress["status"] in ("finalized", "failed"):
            break
        time.sleep(0.05)

    assert observed is not None, "expected to observe the run while it was executing"
    assert 0 <= observed["progress"]["percent"] < 100
    assert observed["progress"]["phase"]

    activity = client.get(f"/api/runs/{run_id}/activity").json()
    assert activity["count"] == len(activity["activity"])
    assert activity["activity"]

    wait_for(manager, run_id)


def test_shap_explanations_are_served_when_enabled(web_client, web_dataset_path):
    client, manager = web_client(caller=_accepted_caller(), explain=True)
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]
    wait_for(manager, run_id)

    status = client.get(f"/api/runs/{run_id}").json()
    assert status["run"]["status"] == "finalized"
    shap = status["shap"]
    assert shap is not None
    assert shap["top_features"]
    assert all("feature" in item for item in shap["top_features"])

    report = client.get(f"/api/runs/{run_id}/report").json()["report"]
    assert report["shap_summary"]
    assert report["shap_summary"]["top_features"]


# --- Clarification ----------------------------------------------------------


def test_a_low_confidence_run_asks_one_question_and_resumes(web_client, web_dataset_path):
    caller = ScriptedCaller(
        requirement=requirement_payload(confidence=0.4),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    client, manager = web_client(caller=caller)
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]

    paused_state = wait_for(manager, run_id)
    assert paused_state["status"] == "awaiting_clarification"

    paused = client.get(f"/api/runs/{run_id}").json()
    assert paused["clarification"] is not None
    assert paused["clarification"]["round"] == 1
    assert "churn" in paused["clarification"]["columns"]
    assert paused["progress"]["phase"] == "Waiting for your answer"

    assert client.get(f"/api/runs/{run_id}/report").status_code == 409
    assert client.get(f"/api/runs/{run_id}/model").status_code == 404

    answer = client.post(f"/api/runs/{run_id}/clarify", json={"answer": "churn"})
    assert answer.status_code == 200, answer.text

    final_state = wait_for(manager, run_id)
    assert final_state["status"] == "finalized"

    final = client.get(f"/api/runs/{run_id}").json()
    assert final["run"]["clarification_rounds"] == 1
    assert final["requirement"]["target_confidence"] == 1.0
    assert final["clarification"] is None
    assert any(
        item["title"] == "Clarification answered" for item in final["activity"]
    )
    assert final["report_available"] is True


def test_an_empty_clarification_answer_is_rejected(web_client, web_dataset_path):
    caller = ScriptedCaller(requirement=requirement_payload(confidence=0.4))
    client, manager = web_client(caller=caller)
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]
    wait_for(manager, run_id)

    response = client.post(f"/api/runs/{run_id}/clarify", json={"answer": "   "})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_answer"

    client.post(f"/api/runs/{run_id}/cancel")
    manager.wait(run_id, 120)


def test_an_unreachable_agent_fails_the_run_with_a_message(web_client, web_dataset_path):
    # No replies are queued, so the Requirement Agent call fails the way a
    # missing or broken provider token does in a real deployment.
    client, manager = web_client(caller=ScriptedCaller())
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]

    state = wait_for(manager, run_id)
    assert state["status"] == "failed"

    status = client.get(f"/api/runs/{run_id}").json()
    assert status["run"]["status"] == "failed"
    assert status["run"]["error"]
    assert status["run"]["failed_node"] == "understand"
    assert status["report_available"] is False
    assert status["model_available"] is False
    assert any(item["kind"] == "error" for item in status["activity"])
    assert client.get(f"/api/runs/{run_id}/report").status_code == 409
    assert client.get(f"/api/runs/{run_id}/model").status_code == 404


# --- Cancel and retry -------------------------------------------------------


def test_cancelling_a_paused_run_records_the_cancellation(web_client, web_dataset_path):
    caller = ScriptedCaller(requirement=requirement_payload(confidence=0.4))
    client, manager = web_client(caller=caller)
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]
    wait_for(manager, run_id)

    response = client.post(f"/api/runs/{run_id}/cancel")
    assert response.status_code == 200, response.text

    state = wait_for(manager, run_id)
    assert state["status"] in ("failed", "finalized")
    assert state.get("cancelled") is True

    status = client.get(f"/api/runs/{run_id}").json()
    assert status["run"]["cancelled"] is True
    assert status["run"]["status"] in ("failed", "finalized")


def test_retry_creates_a_new_run_with_the_same_inputs(web_client, web_dataset_path):
    client, manager = web_client(caller=_accepted_caller())
    record = upload_dataset(client, web_dataset_path)
    run_id = _create(client, record["dataset_id"]).json()["run"]["id"]
    wait_for(manager, run_id)

    response = client.post(f"/api/runs/{run_id}/retry")
    assert response.status_code == 201, response.text
    payload = response.json()
    retried_id = payload["run"]["id"]
    assert retried_id != run_id
    assert payload["run"]["dataset_name"] == "churn.csv"
    assert payload["run"]["goal"] == "predict which customers will churn"

    client.post(f"/api/runs/{retried_id}/cancel")
    manager.wait(retried_id, 120)
