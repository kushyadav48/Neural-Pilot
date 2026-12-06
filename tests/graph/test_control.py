"""Clarification, cancellation, recovery, verification retries and fallbacks."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import (
    ScriptedCaller,
    plan_payload,
    reflection_payload,
    requirement_payload,
)
from neuralpilot import config
from neuralpilot.engine.runner import run_plan
from neuralpilot.graph.context import RunContext


class OnePlanningFailure(ScriptedCaller):
    """Fails the first planning call, then answers normally."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.failed_once = False

    def __call__(self, prompt, schema, *, system=None, metadata=None):
        if schema.__name__ == "PlanSpec" and not self.failed_once:
            self.failed_once = True
            self.prompts.append(prompt)
            self.calls.append("PlanSpec")
            raise RuntimeError("the planning provider timed out")
        return super().__call__(prompt, schema, system=system, metadata=metadata)


# --- Clarification ------------------------------------------------------------------


def test_a_low_confidence_target_pauses_and_resumes(
    make_orchestrator, dataset_path
):
    caller = ScriptedCaller(
        requirement=requirement_payload(confidence=0.2),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    orchestrator = make_orchestrator(caller=caller)
    created = orchestrator.create_run(dataset_path, "predict churn", max_iterations=3)

    paused = orchestrator.run_to_completion(created["run_id"])

    assert paused["status"] == "awaiting_clarification"
    assert "Which column should be predicted" in paused["clarification_question"]
    assert paused["iteration"] == 0
    assert caller.calls == ["RequirementSpec"]
    # Asking again does not consume the pause.
    assert orchestrator.run_to_completion(created["run_id"])["status"] == (
        "awaiting_clarification"
    )

    resumed = orchestrator.apply_clarification(created["run_id"], "churn")

    assert resumed["status"] == "finalized"
    assert resumed["requirement"].target_column == "churn"
    assert resumed["requirement"].target_confidence == 1.0
    assert resumed["clarification_resolved"] is True
    assert resumed["clarification_rounds"] == 1
    assert resumed["agent_decisions"][1]["outcome"] == "clarified"
    assert resumed["final_report"]["target_column"] == "churn"


def test_an_answer_without_a_column_name_asks_once_more_then_fails(
    make_orchestrator, dataset_path
):
    caller = ScriptedCaller(requirement=requirement_payload(confidence=0.1))
    orchestrator = make_orchestrator(caller=caller)
    created = orchestrator.create_run(dataset_path, "predict something")
    orchestrator.run_to_completion(created["run_id"])

    first = orchestrator.apply_clarification(created["run_id"], "not a real column")

    assert first["status"] == "awaiting_clarification"
    assert first["clarification_rounds"] == 1
    assert "Which column should be predicted" in first["clarification_question"]
    assert "'churn'" in first["clarification_question"]

    second = orchestrator.apply_clarification(created["run_id"], "still nonsense")

    assert second["status"] == "failed"
    assert second["clarification_rounds"] == config.MAX_CLARIFICATION_ROUNDS
    assert "does not name a column" in second["error"]
    assert second["failed_node"] == "clarify"
    assert caller.calls == ["RequirementSpec"]


# --- Cancellation -------------------------------------------------------------------


def test_cancelling_before_a_run_starts_fails_it_cleanly(
    make_orchestrator, dataset_path
):
    caller = ScriptedCaller(requirement=requirement_payload())
    orchestrator = make_orchestrator(caller=caller)
    created = orchestrator.create_run(dataset_path, "predict churn")

    cancelled = orchestrator.cancel(created["run_id"])
    assert cancelled["cancelled"] is True

    final = orchestrator.run_to_completion(created["run_id"])

    assert final["status"] == "failed"
    assert "cancelled" in final["error"]
    assert final["best"] is None
    assert caller.calls == []
    assert orchestrator.status(created["run_id"]) == "failed"


def test_cancelling_mid_run_keeps_the_completed_attempt(
    make_orchestrator, dataset_path
):
    caller = ScriptedCaller(
        requirement=requirement_payload(),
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
    created = orchestrator.create_run(dataset_path, "predict churn", max_iterations=4)

    final = orchestrator.run_to_completion(created["run_id"])

    assert final["status"] == "finalized"
    assert final["best"] is not None
    assert len(final["iteration_logs"]) == 1
    assert final["final_report"]["final_decision"] == "stop"
    assert final["final_report"]["final_decision_forced"] is True
    assert "cancelled" in final["final_report"]["final_decision_rationale"]
    assert (Path(config.MODELS_DIR) / f"{created['run_id']}.joblib").is_file()


# --- Recovery ------------------------------------------------------------------------


def test_a_paused_run_resumes_in_a_new_orchestrator(
    make_orchestrator, dataset_path
):
    caller_a = ScriptedCaller(requirement=requirement_payload(confidence=0.15))
    first = make_orchestrator(caller=caller_a)
    created = first.create_run(dataset_path, "predict churn", max_iterations=3)
    paused = first.run_to_completion(created["run_id"])
    assert paused["status"] == "awaiting_clarification"
    first.close()

    caller_b = ScriptedCaller(
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    second = make_orchestrator(caller=caller_b)

    # The paused run and its question survived the process and the graph.
    restored = second.get_state(created["run_id"])
    assert restored["status"] == "awaiting_clarification"
    assert restored["clarification_question"] == paused["clarification_question"]

    final = second.apply_clarification(created["run_id"], "churn")

    assert final["status"] == "finalized"
    assert caller_b.calls == ["PlanSpec", "ReflectionOutput", "PlanSpec", "ReflectionOutput"]
    assert len(final["iteration_logs"]) == 2

    # A finished run is idempotent: no call is made and the state is unchanged.
    again = second.run_to_completion(created["run_id"])
    assert again["status"] == "finalized"
    assert again["final_report"] == final["final_report"]
    assert caller_b.calls == ["PlanSpec", "ReflectionOutput", "PlanSpec", "ReflectionOutput"]


# --- Verification retries and fallbacks ----------------------------------------------


def test_a_rejected_plan_is_retried_before_anything_executes(
    start_run, sparse_target_dataset
):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[
            plan_payload(model="LinearModel"),
            plan_payload(model="DecisionTree"),
            plan_payload(model="RandomForest"),
        ],
        reflections=[],
        dataset=sparse_target_dataset,
        max_iterations=2,
    )

    assert state["status"] == "failed"
    assert state["best"] is None
    kinds = [failure["kind"] for failure in state["verification_failures"]]
    # Three planner plans plus the deterministic fallback, each rejected.
    assert kinds == ["verification"] * 4
    assert "missing values" in state["error"]
    assert state["iteration"] == 1
    assert caller.calls.count("PlanSpec") == config.MAX_PLAN_ATTEMPTS


def test_a_planning_failure_falls_back_to_the_deterministic_plan(start_run):
    caller = OnePlanningFailure(
        requirement=requirement_payload(),
        plans=[plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
    )
    orchestrator, caller, state = start_run(
        caller=caller,
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    first, second = state["iteration_logs"]
    assert first.plan_source == "deterministic_fallback"
    assert second.plan_source == "planner"
    assert any(
        fallback["category"] == "plan" and fallback["selected"] == "deterministic_fallback"
        for fallback in first.fallbacks
    )
    errors = [error for error in state["execution_errors"] if error["node"] == "plan"]
    assert errors and "timed out" in errors[0]["error"]
    assert state["final_report"]["final_decision"] == "accept"
    assert state["final_report"]["attempt_count"] == 2
    assert state["final_report"]["fallbacks"][0]["category"] == "plan"
    assert any(
        error["node"] == "plan" for error in state["final_report"]["execution_errors"]
    )


def test_a_run_that_cannot_plan_before_its_cap_still_keeps_its_best_attempt(
    start_run,
):
    from conftest import PlanFailureCaller

    caller = PlanFailureCaller(
        requirement=requirement_payload(),
        reflections=[reflection_payload(weakest="hyperparameters")],
    )
    orchestrator, caller, state = start_run(caller=caller, max_iterations=2)

    assert state["status"] == "finalized"
    assert state["best"] is not None
    assert state["final_report"]["final_decision"] == "stop"
    assert state["final_report"]["final_decision_forced"] is True
    assert state["iteration_logs"][0].plan_source == "deterministic_fallback"
    # The fallback executed on iteration 1; iteration 2 could not plan at all.
    assert any(error["node"] == "plan" for error in state["execution_errors"])
    assert state["duplicate_rejections"] >= 1


# --- Guards --------------------------------------------------------------------------


def test_create_run_refuses_a_missing_dataset(make_orchestrator, tmp_path):
    orchestrator = make_orchestrator(caller=ScriptedCaller())
    from neuralpilot.errors import DatasetLoadError

    with pytest.raises(DatasetLoadError):
        orchestrator.create_run(tmp_path / "missing.csv", "predict churn")


def test_create_run_refuses_an_existing_run_id(make_orchestrator, dataset_path):
    orchestrator = make_orchestrator(caller=ScriptedCaller())
    orchestrator.create_run(dataset_path, "predict churn", run_id="fixed-run")

    with pytest.raises(ValueError):
        orchestrator.create_run(dataset_path, "predict churn", run_id="fixed-run")


def test_apply_clarification_requires_a_paused_run(make_orchestrator, dataset_path):
    orchestrator = make_orchestrator(caller=ScriptedCaller(requirement=requirement_payload()))
    created = orchestrator.create_run(dataset_path, "predict churn")

    with pytest.raises(ValueError):
        orchestrator.apply_clarification(created["run_id"], "churn")
