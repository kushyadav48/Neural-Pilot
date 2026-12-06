"""Routing is a pure function of state: no LLM, no data, no mutation."""

from __future__ import annotations

from neuralpilot import config
from neuralpilot.graph import routing


def test_a_node_error_always_routes_to_fail():
    state = {"error": "boom", "failed_node": "execute", "plan": {"any": "plan"}}

    assert routing.after_receive_inputs(state) == "fail"
    assert routing.after_extract_metadata(state) == "fail"
    assert routing.after_prepare(state) == "fail"
    assert routing.after_retrieve_knowledge(state) == "fail"
    assert routing.after_start_iteration(state) == "fail"
    assert routing.after_plan(state) == "fail"
    assert routing.after_verify_plan(state) == "fail"
    assert routing.after_execute(state) == "fail"
    assert routing.after_evaluate(state) == "fail"
    assert routing.after_decide(state) == "fail"
    assert routing.after_finalize(state) == "fail"


def test_a_stop_finalizes_a_completed_attempt_and_fails_without_one():
    assert routing.after_start_iteration({"stop_requested": "budget", "best": object()}) == (
        "finalize"
    )
    assert routing.after_start_iteration({"stop_requested": "budget"}) == "fail"
    assert routing.after_execute({"cancelled": True, "best": object()}) == "finalize"
    assert routing.after_reflect({"cancelled": True}) == "fail"


def test_a_low_confidence_target_asks_for_clarification():
    state = {"status": "awaiting_clarification", "clarification_question": "which column?"}

    assert routing.after_understand(state) == "clarify"
    assert routing.after_understand({"status": "running"}) == "prepare"


def test_an_invalid_answer_asks_again_and_an_exhausted_one_fails():
    assert routing.after_clarify({"status": "awaiting_clarification"}) == "clarify"
    assert routing.after_clarify({"clarification_failed": "no such column"}) == "fail"
    assert routing.after_clarify({"status": "running"}) == "prepare"


def test_a_verified_plan_executes_and_a_rejected_one_is_retried():
    assert routing.after_verify_plan({"plan": object(), "plan_attempt": 1}) == "execute"
    assert routing.after_verify_plan({"plan": None, "plan_attempt": 1}) == "plan"
    assert routing.after_verify_plan({"plan": None, "plan_attempt": 3}) == "plan"


def test_a_rejected_fallback_stops_instead_of_looping():
    state = {
        "plan": None,
        "plan_attempt": config.MAX_PLAN_ATTEMPTS,
        "plan_source": "deterministic_fallback",
        "best": object(),
    }

    assert routing.after_verify_plan(state) == "finalize"
    assert routing.after_verify_plan({**state, "best": None}) == "fail"


def test_an_execution_error_retries_planning_then_stops():
    retry = {"execution_failure": "engine failed", "plan_attempt": 1, "best": object()}
    stop = {"execution_failure": "engine failed", "plan_attempt": 3, "best": object()}

    assert routing.after_execute(retry) == "plan"
    assert routing.after_execute(stop) == "finalize"
    assert routing.after_execute({**stop, "best": None}) == "fail"
    assert routing.after_execute({}) == "fail"


def test_the_decision_controls_the_loop():
    from neuralpilot.schemas import DecisionOutput

    assert routing.after_decide(
        {"decision": DecisionOutput(decision="accept", rationale="good"), "best": object()}
    ) == "finalize"
    assert routing.after_decide(
        {"decision": DecisionOutput(decision="refine", rationale="again")}
    ) == "start_iteration"
    assert routing.after_decide(
        {"decision": DecisionOutput(decision="stop", rationale="done"), "best": object()}
    ) == "finalize"
    assert routing.after_decide(
        {"decision": DecisionOutput(decision="stop", rationale="done")}
    ) == "fail"
    assert routing.after_decide({}) == "fail"


def test_finalize_requires_a_report_before_persisting():
    assert routing.after_finalize({"final_report": {"run_id": "x"}}) == "persist"
    assert routing.after_finalize({}) == "fail"
    assert routing.after_persist({}) == "end"


def test_the_recursion_limit_grows_with_the_iteration_cap():
    small = routing.recursion_limit(2)
    large = routing.recursion_limit(8)

    assert small < large
    assert small > 2 * 10
