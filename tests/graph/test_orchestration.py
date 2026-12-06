"""End-to-end graph runs: acceptance, refinement, replanning and stopping.

Every test drives the real `StateGraph` with the real deterministic engine on a
120-row dataset. The only stand-in is the LLM transport: a `ScriptedCaller`
answers the Requirement, Planning and Reflection agents from queues of Pydantic
payloads.
"""

from __future__ import annotations

from pathlib import Path

from conftest import (
    plan_payload,
    reflection_payload,
    requirement_payload,
    suggestion_payload,
)
from neuralpilot import config
from neuralpilot.memory.store import ExperimentRepository


def field(value, name):
    """Read a field from a Pydantic model or a plain dict."""
    return value[name] if isinstance(value, dict) else getattr(value, name)


def decisions(state) -> list[str]:
    return [log.decision for log in state["iteration_logs"]]


def test_a_feasible_run_is_accepted_and_saved(start_run):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    assert decisions(state) == ["replan", "accept"]
    assert len(state["attempts"]) == 2
    assert field(state["decision"], "decision") == "accept"
    assert state["iteration_logs"][-1].decision_forced is False

    report = state["final_report"]
    assert report["model_family"] in {"LinearModel", "DecisionTree"}
    assert report["attempt_count"] == 2
    assert report["feasible"] is True
    assert report["acceptable"] is True
    assert report["final_decision"] == "accept"
    assert report["best_signature"]
    assert report["run_history"][0]["iteration"] == 1
    assert report["verification_failures"] == []
    assert report["execution_errors"] == []
    assert {entry["agent"] for entry in report["agent_decisions"]} >= {
        "requirement",
        "planning",
        "reflection",
        "decision",
    }

    model_path = Path(report["model_path"])
    assert model_path.is_file()
    assert model_path.name == f"{state['run_id']}.joblib"
    assert (Path(config.REPORTS_DIR) / f"{state['run_id']}.json").is_file()

    stored = ExperimentRepository().get(state["run_id"])
    assert stored is not None
    assert stored.run_id == state["run_id"]
    assert stored.final_decision == "accept"
    assert stored.model_family == report["model_family"]
    assert len(ExperimentRepository().iterations(state["run_id"])) == 2

    agents = {entry["agent"] for entry in state["agent_decisions"]}
    assert {"requirement", "planning", "reflection", "decision"} <= agents
    assert caller.calls == [
        "RequirementSpec",
        "PlanSpec",
        "ReflectionOutput",
        "PlanSpec",
        "ReflectionOutput",
    ]


def test_the_engine_executes_exactly_the_verified_plan(start_run):
    executed: list[dict] = []
    from neuralpilot.engine.runner import run_plan

    def recording_executor(frame, plan, *, problem_type, target_column, settings):
        executed.append(
            {
                "model_family": plan.model_family,
                "tuner": plan.tuning.component,
                "problem_type": problem_type,
                "target_column": target_column,
                "run_id": settings.run_id,
            }
        )
        return run_plan(
            frame,
            plan,
            problem_type=problem_type,
            target_column=target_column,
            settings=settings,
        )

    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
        executor=recording_executor,
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    assert [item["model_family"] for item in executed] == ["LinearModel", "DecisionTree"]
    run_id = state["run_id"]
    assert [item["run_id"] for item in executed] == [f"{run_id}-i1", f"{run_id}-i2"]
    assert all(item["target_column"] == "churn" for item in executed)
    assert all(item["problem_type"] == "classification" for item in executed)


def test_a_reflection_proposal_refines_the_next_plan(start_run):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(
                weakest="model_family",
                action="change_model",
                suggestions=[suggestion_payload(component="DecisionTree")],
            ),
            reflection_payload(weakest="hyperparameters"),
        ],
        max_iterations=3,
    )

    assert decisions(state) == ["refine", "accept"]
    assert state["iteration_logs"][0].weakest_block == "model_family"
    # The second planning call is the refinement: it is told the previous plan.
    refinement_prompt = caller.prompts[3].lower()
    assert "refinement" in refinement_prompt
    assert "only the 'model_family' block may change" in refinement_prompt
    assert state["final_report"]["final_decision"] == "accept"


def test_a_replan_asks_for_a_fresh_plan(start_run):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
        max_iterations=3,
    )

    assert decisions(state) == ["replan", "accept"]
    second_plan_prompt = caller.prompts[3].lower()
    assert "this is a refinement" not in second_plan_prompt
    assert "previous plan (the blocks that may not change)" not in second_plan_prompt


def test_the_iteration_cap_stops_the_run_and_keeps_the_best_attempt(start_run):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[plan_payload(model="LinearModel"), plan_payload(model="DecisionTree")],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(
                weakest="model_family",
                action="change_model",
                suggestions=[suggestion_payload(component="RandomForest")],
            ),
        ],
        max_iterations=2,
    )

    assert state["status"] == "finalized"
    assert decisions(state) == ["replan", "stop"]
    decision = state["decision"]
    assert field(decision, "decision") == "stop"
    assert field(decision, "forced") is True
    assert "cap of 2" in field(decision, "rationale")
    assert state["best"] is not None
    assert state["final_report"]["final_decision"] == "stop"
    assert state["final_report"]["final_decision_forced"] is True


def test_an_infeasible_best_attempt_is_replanned_until_the_cap(start_run):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(
            constraints=[
                {
                    "name": "min_primary_metric",
                    "kind": "hard",
                    "threshold": 0.99,
                    "source": "user_text",
                }
            ]
        ),
        plans=[
            plan_payload(model="LinearModel"),
            plan_payload(model="DecisionTree"),
            plan_payload(model="RandomForest"),
        ],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
            reflection_payload(weakest="feature_engineering"),
        ],
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    assert decisions(state) == ["replan", "replan", "stop"]
    assert state["final_report"]["feasible"] is False
    assert state["final_report"]["acceptable"] is False
    assert state["final_report"]["constraint_table"][0]["passed"] is False
    assert state["final_report"]["closest_per_violation"]
    # The best attempt is kept even though nothing was feasible.
    assert state["best"] is not None
    assert state["attempts"]


def test_a_repeated_plan_is_never_executed_twice(start_run):
    orchestrator, caller, state = start_run(
        requirement=requirement_payload(),
        plans=[
            plan_payload(model="LinearModel"),
            plan_payload(model="LinearModel"),
            plan_payload(model="DecisionTree"),
        ],
        reflections=[
            reflection_payload(weakest="hyperparameters"),
            reflection_payload(weakest="preprocessing"),
        ],
        max_iterations=3,
    )

    assert state["status"] == "finalized"
    assert state["duplicate_rejections"] == 1
    assert any(
        failure["kind"] == "duplicate" for failure in state["verification_failures"]
    )
    assert len(state["attempts"]) == 2
    assert [attempt.model_family for attempt in state["attempts"]] == [
        "LinearModel",
        "DecisionTree",
    ]
    assert decisions(state) == ["replan", "accept"]
    assert any(
        failure["kind"] == "duplicate"
        for failure in state["final_report"]["verification_failures"]
    )
