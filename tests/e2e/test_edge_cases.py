"""Part B: edge cases, exercised through the real workflow.

Upload rejections, missing targets, missing values, imbalance, high cardinality,
small and large datasets, unsupported components, LLM timeouts, invalid
structured output, training failures, cancellation and interruption.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from conftest import ScriptedCaller, plan_payload, reflection_payload, requirement_payload
from neuralpilot.engine.runner import run_plan
from neuralpilot.errors import (
    DatasetLoadError,
    LLMTransportError,
    TrainingError,
)
from neuralpilot.graph.context import RunContext
from neuralpilot.web.datasets import DatasetNotFoundError, DatasetStore


class TimeoutOnce(ScriptedCaller):
    """Fails the first planning call the way a provider timeout does."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.failed = False

    def __call__(self, prompt, schema, *, system=None, metadata=None):
        if schema.__name__ == "PlanSpec" and not self.failed:
            self.failed = True
            self.calls.append("PlanSpec")
            self.prompts.append(prompt)
            raise LLMTransportError("the planning provider timed out after 90s")
        return super().__call__(prompt, schema, system=system, metadata=metadata)


# --- Uploads ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "payload", "message"),
    [
        ("empty.csv", b"", "empty"),
        ("header_only.csv", b"age,churn\n", "no data rows"),
        ("ragged.csv", b"age,churn\n1,0,9\n", "malformed"),
        ("duplicate.csv", b"age,age\n1,2\n", "duplicate"),
        ("notes.txt", b"age,churn\n1,0\n", "only .csv"),
    ],
)
def test_an_unusable_upload_is_rejected(tmp_path, name, payload, message):
    store = DatasetStore(tmp_path / "uploads")

    with pytest.raises(DatasetLoadError, match=message):
        store.save(name, io.BytesIO(payload))

    # A rejected upload leaves nothing behind that a later request could read.
    assert not (tmp_path / "uploads").exists() or not list(
        (tmp_path / "uploads").glob("*/*.csv")
    )


def test_unknown_dataset_ids_are_refused(tmp_path, classification_dataset):
    store = DatasetStore(tmp_path / "uploads")
    record = store.save("churn.csv", io.BytesIO(classification_dataset.read_bytes()))

    with pytest.raises(DatasetNotFoundError):
        store.get("../../experiments.sqlite3")
    with pytest.raises(DatasetNotFoundError):
        store.get("0" * 31)
    assert store.get(record["dataset_id"])["dataset_id"] == record["dataset_id"]


# --- Missing target ------------------------------------------------------------------


def test_a_missing_target_is_caught_before_anything_is_planned(
    run_workflow, classification_dataset
):
    caller = ScriptedCaller(
        requirement=requirement_payload(target="revenue", problem_type="classification"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    orchestrator, caller, state = run_workflow(
        dataset=classification_dataset,
        caller=caller,
        max_iterations=3,
    )

    # The requirement agent refuses to plan against a column that is not there.
    assert state["status"] == "awaiting_clarification"
    assert "Which column should be predicted" in state["clarification_question"]
    assert state["iteration"] == 0
    assert state["attempts"] == []
    assert state["plan"] is None
    assert state["final_report"] is None
    assert caller.calls == ["RequirementSpec"]

    # Answering with a real column resumes the same run and completes it.
    final = orchestrator.apply_clarification(state["run_id"], "churn")
    assert final["status"] == "finalized"
    assert final["requirement"].target_column == "churn"
    assert final["requirement"].target_confidence == 1.0
    assert final["final_report"]["target_column"] == "churn"


# --- Missing values, imbalance, cardinality ------------------------------------------


def test_missing_feature_values_are_imputed_and_the_run_completes(
    run_workflow, missing_values_dataset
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
        dataset=missing_values_dataset, caller=caller, max_iterations=3
    )

    assert state["status"] == "finalized"
    assert state["final_report"] is not None
    codes = {issue["code"] for issue in state["data_quality"]["issues"]}
    assert "missing_values" in codes
    assert len(state["attempts"]) == 2
    assert state["last_attempt_result"].cv["f1_weighted"].mean is not None


def test_an_imbalanced_target_uses_a_macro_metric_and_class_weights(
    run_workflow, imbalanced_dataset
):
    weights: list[str | None] = []

    def recording_executor(frame, plan, *, problem_type, target_column, settings):
        outcome = run_plan(
            frame,
            plan,
            problem_type=problem_type,
            target_column=target_column,
            settings=settings,
        )
        weights.append(outcome.attempt.class_weight)
        return outcome

    caller = ScriptedCaller(
        requirement=requirement_payload(target="outcome"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=imbalanced_dataset,
        caller=caller,
        executor=recording_executor,
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    assert state["attempts"][0].primary_metric == "f1_macro"
    assert weights and all(value == "balanced" for value in weights)
    imbalance = [
        issue
        for issue in state["data_quality"]["issues"]
        if issue["code"] == "class_imbalance"
    ]
    assert imbalance


def test_high_cardinality_features_resolve_to_a_usable_encoder(
    run_workflow, high_cardinality_dataset
):
    caller = ScriptedCaller(
        requirement=requirement_payload(target="converted"),
        plans=[
            plan_payload(model="LinearModel", encoder="TargetEncoder"),
            plan_payload(model="DecisionTree"),
        ],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=high_cardinality_dataset, caller=caller, max_iterations=3
    )

    assert state["status"] == "finalized"
    assert state["categorical_cardinality"] == 40
    codes = {issue["code"] for issue in state["data_quality"]["issues"]}
    assert "high_cardinality_categorical" in codes
    fallbacks = state["final_report"]["fallbacks"]
    assert any(record["requested"] == "TargetEncoder" for record in fallbacks)
    assert state["final_report"]["model_family"] != "TargetEncoder"


# --- Small and large datasets ---------------------------------------------------------


def test_a_small_dataset_still_produces_a_report(run_workflow, small_dataset):
    caller = ScriptedCaller(
        requirement=requirement_payload(target="target"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=small_dataset, caller=caller, max_iterations=3
    )

    assert state["status"] == "finalized"
    report = state["final_report"]
    assert report["data"]["n_rows"] == 44
    assert report["holdout_metrics"]
    assert Path(report["model_path"]).is_file()


def test_a_large_dataset_is_profiled_and_trained_without_truncation(
    run_workflow, large_dataset
):
    caller = ScriptedCaller(
        requirement=requirement_payload(
            target="outcome", problem_type="regression", metric="r2"
        ),
        plans=[
            plan_payload(model="LinearModel"),
            plan_payload(model="LinearModel", scaler="MinMaxScaler"),
        ],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=large_dataset,
        caller=caller,
        goal="predict the measured outcome",
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    report = state["final_report"]
    assert report["data"]["n_rows"] == 6000
    assert report["data"]["n_cols"] == 7
    assert report["holdout_metrics"]["r2"] > 0.9
    assert report["attempt_count"] == 2


# --- Unsupported components, LLM failures ---------------------------------------------


def test_unsupported_components_are_substituted_and_reported(
    run_workflow, classification_dataset
):
    caller = ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[
            plan_payload(model="NeuralNet", scaler="MagicScaler", tuning="GridSearchCV"),
            plan_payload(model="DecisionTree"),
        ],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=classification_dataset, caller=caller, max_iterations=3
    )

    assert state["status"] == "finalized"
    requested = {record.requested for record in state["unsupported_recommendations"]}
    assert {"NeuralNet", "MagicScaler", "GridSearchCV"} <= requested
    fallbacks = state["final_report"]["fallbacks"]
    assert {"MagicScaler", "NeuralNet"} <= {record["requested"] for record in fallbacks}
    assert state["final_report"]["model_family"] not in {
        "NeuralNet",
        "MagicScaler",
        "GridSearchCV",
    }
    assert state["final_report"]["model_path"]


def test_an_llm_timeout_on_planning_falls_back_to_the_deterministic_plan(
    run_workflow, classification_dataset
):
    caller = TimeoutOnce(
        requirement=requirement_payload(target="churn"),
        plans=[plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=classification_dataset, caller=caller, max_iterations=3
    )

    assert state["status"] == "finalized"
    assert state["iteration_logs"][0].plan_source == "deterministic_fallback"
    assert any(error["node"] == "plan" for error in state["execution_errors"])
    assert "timed out" in state["execution_errors"][0]["error"]
    assert state["final_report"]["attempt_count"] == 2


def test_an_invalid_structured_reply_fails_the_run_cleanly(
    run_workflow, classification_dataset, make_orchestrator
):
    invalid = requirement_payload(target="churn")
    invalid["target_confidence"] = 2.5
    caller = ScriptedCaller(requirement=invalid)
    orchestrator, _caller, state = run_workflow(
        dataset=classification_dataset, caller=caller, max_iterations=2
    )

    assert state["status"] == "failed"
    assert state["failed_node"] == "understand"
    assert state["error"]
    assert state["final_report"] is None

    # The failure is contained: a new run on the same store still works.
    good = ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    fresh = make_orchestrator(caller=good)
    created = fresh.create_run(classification_dataset, "predict churn", max_iterations=3)
    assert fresh.run_to_completion(created["run_id"])["status"] == "finalized"


def test_training_failures_are_recorded_and_end_the_run_cleanly(
    run_workflow, classification_dataset
):
    def failing_executor(frame, plan, *, problem_type, target_column, settings):
        raise TrainingError(
            "the estimator diverged during fit", details={"family": plan.model_family}
        )

    caller = ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[
            plan_payload(model="LinearModel"),
            plan_payload(model="DecisionTree"),
            plan_payload(model="RandomForest"),
        ],
    )
    _orchestrator, _caller, state = run_workflow(
        dataset=classification_dataset,
        caller=caller,
        executor=failing_executor,
        max_iterations=3,
    )

    assert state["status"] == "failed"
    assert "TrainingError" in state["error"]
    assert "diverged" in state["error"]
    assert state["final_report"] is None
    assert state["attempts"] == []
    assert state["model_path"] is None
    assert len(state["execution_errors"]) == 3
    assert all(error["node"] == "execute" for error in state["execution_errors"])


# --- Cancellation and interruption ----------------------------------------------------


def test_cancelling_mid_run_keeps_the_completed_attempt(
    make_orchestrator, classification_dataset
):
    caller = ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[plan_payload(model="LinearModel")],
        reflections=[reflection_payload(weakest="hyperparameters")],
    )
    context = RunContext(llm=caller)

    def cancelling_executor(frame, plan, *, problem_type, target_column, settings):
        run_id = settings.run_id.rsplit("-i", 1)[0]
        context.mark_cancelled(run_id)
        return run_plan(
            frame,
            plan,
            problem_type=problem_type,
            target_column=target_column,
            settings=settings,
        )

    context.executor = cancelling_executor
    orchestrator = make_orchestrator(context=context)
    created = orchestrator.create_run(classification_dataset, "predict churn", max_iterations=4)
    state = orchestrator.run_to_completion(created["run_id"])

    assert state["status"] == "finalized"
    assert len(state["iteration_logs"]) == 1
    report = state["final_report"]
    assert report["final_decision"] == "stop"
    assert report["final_decision_forced"] is True
    assert "cancelled" in report["final_decision_rationale"]
    assert Path(report["model_path"]).is_file()


def test_an_interrupted_run_resumes_from_its_checkpoint(
    make_orchestrator, classification_dataset
):
    def interrupted_executor(frame, plan, *, problem_type, target_column, settings):
        raise SystemExit("the process was interrupted mid-execution")

    first_caller = ScriptedCaller(
        requirement=requirement_payload(target="churn"),
        plans=[plan_payload(model="LinearModel")],
    )
    first = make_orchestrator(caller=first_caller, executor=interrupted_executor)
    created = first.create_run(classification_dataset, "predict churn", max_iterations=3)

    with pytest.raises(SystemExit):
        first.run_to_completion(created["run_id"])

    interrupted = first.get_state(created["run_id"])
    assert interrupted["status"] == "running"
    assert interrupted["plan"] is not None
    assert interrupted["attempts"] == []
    first.close()

    resumed_caller = ScriptedCaller(
        plans=[plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    second = make_orchestrator(caller=resumed_caller)
    final = second.run_to_completion(created["run_id"])

    assert final["status"] == "finalized"
    assert len(final["iteration_logs"]) == 2
    assert len(final["attempts"]) == 2
    assert resumed_caller.calls == [
        "ReflectionOutput",
        "PlanSpec",
        "ReflectionOutput",
    ]
    assert Path(final["final_report"]["model_path"]).is_file()
