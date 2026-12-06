"""Reflection Agent: weakest block and the deterministic proposal guard."""

from __future__ import annotations

from neuralpilot.agents.reflection_agent import guard_reflection, reflect
from neuralpilot.schemas import PlanSpec, ReflectionOutput, ValidationReport


def plan(**overrides) -> PlanSpec:
    data = {
        "preprocessing": [{"category": "scaler", "component": "StandardScaler"}],
        "model_family": "RandomForest",
        "tuning": {"component": "OptunaRandom", "n_trials": 10},
    }
    data.update(overrides)
    return PlanSpec.model_validate(data)


def validation(**overrides) -> ValidationReport:
    data = {
        "composite_score": 0.7,
        "accuracy_norm": 0.75,
        "latency_norm": 0.3,
        "interp_norm": 0.6,
        "raw_metrics": {"f1_weighted": 0.75},
        "per_block_diagnostics": [{"block": "model_family", "duration_seconds": 1.0}],
        "constraint_results": [
            {
                "name": "max_latency_ms_per_1k",
                "kind": "hard",
                "threshold": 50,
                "measured": 30,
                "passed": True,
                "explanation": "within the limit",
            },
            {
                "name": "max_cv_std",
                "kind": "soft",
                "threshold": 0.1,
                "measured": 0.2,
                "passed": False,
                "explanation": "the CV spread is above the limit",
            },
        ],
        "feasible": True,
    }
    data.update(overrides)
    return ValidationReport.model_validate(data)


def reflection(**overrides) -> ReflectionOutput:
    data = {
        "weakest_block": "model_family",
        "rationale": "the forest underfits the interaction",
        "proposed_action": "change_model",
        "suggestions": [
            {
                "category": "model_family",
                "component": "XGBoost",
                "params": {},
                "rationale": "boosting captures the interaction",
            }
        ],
        "violated_constraints": ["max_cv_std"],
    }
    data.update(overrides)
    return ReflectionOutput.model_validate(data)


def test_the_reflection_agent_returns_a_guarded_reply(fake_caller):
    caller = fake_caller(reflection())

    result = reflect(plan(), validation(), llm=caller, iteration=2)

    assert result.weakest_block == "model_family"
    assert [item.component for item in result.suggestions] == ["XGBoost"]
    assert "Plan that produced this attempt" in caller.prompts[0]
    assert "Measured validation report" in caller.prompts[0]
    assert caller.metadata[0] == {"agent": "reflection", "iteration": 2}


def test_suggestions_that_cannot_change_the_weakest_block_are_dropped():
    reply = reflection(
        suggestions=[
            {"category": "model_family", "component": "RandomForest"},
            {"category": "tuner", "component": "OptunaTPE"},
            {"category": "encoder", "component": "TargetEncoder"},
        ]
    )

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert result.suggestions == []
    assert result.proposed_action == "none"
    assert len(result.guard_notes) == 4
    assert any("already uses this model family" in note for note in result.guard_notes)
    assert any("not the weakest block" in note for note in result.guard_notes)
    assert any("action was dropped" in note for note in result.guard_notes)


def test_a_tuner_change_is_dropped_when_the_plan_does_not_tune():
    reply = reflection(
        weakest_block="hyperparameters",
        proposed_action="expand_search",
        suggestions=[
            {
                "category": "tuner",
                "component": "OptunaTPE",
                "rationale": "the search stopped early",
            }
        ],
    )

    result = guard_reflection(
        reply,
        plan=plan(tuning={"component": "NoTuning"}),
        validation=validation(),
    )

    assert result.suggestions == []
    assert any("does not tune" in note for note in result.guard_notes)


def test_an_unregistered_component_is_dropped():
    reply = reflection(
        suggestions=[
            {
                "category": "model_family",
                "component": "LightGBM",
                "rationale": "gradient boosting",
            }
        ]
    )

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert result.suggestions == []
    assert any("not registered" in note for note in result.guard_notes)


def test_a_surviving_suggestion_gets_the_block_action():
    reply = reflection(proposed_action="none")

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert [item.component for item in result.suggestions] == ["XGBoost"]
    assert result.proposed_action == "change_model"
    assert any("proposed action set" in note for note in result.guard_notes)


def test_violated_constraints_keep_only_the_failing_names():
    reply = reflection(violated_constraints=["max_latency_ms_per_1k", "max_cv_std"])

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert result.violated_constraints == ["max_cv_std"]
    assert any(
        "does not show it failing" in note for note in result.guard_notes
    )


def test_duplicate_suggestions_are_kept_once():
    suggestion = {
        "category": "model_family",
        "component": "XGBoost",
        "rationale": "boosting",
    }
    reply = reflection(suggestions=[suggestion, dict(suggestion)])

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert len(result.suggestions) == 1


def test_a_hyperparameter_weakness_keeps_only_tuner_changes():
    reply = reflection(
        weakest_block="hyperparameters",
        proposed_action="expand_search",
        suggestions=[
            {
                "category": "model_family",
                "component": "XGBoost",
                "rationale": "swap the family",
            },
            {
                "category": "tuner",
                "component": "OptunaTPE",
                "rationale": "widen the search",
            },
        ],
    )

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert [item.component for item in result.suggestions] == ["OptunaTPE"]
    assert result.proposed_action == "expand_search"


def test_the_reflection_agent_never_proposes_on_a_healthy_plan():
    reply = reflection(
        weakest_block="preprocessing",
        proposed_action="change_preprocessing",
        suggestions=[
            {
                "category": "scaler",
                "component": "RobustScaler",
                "rationale": "outliers",
            }
        ],
    )

    result = guard_reflection(reply, plan=plan(), validation=validation())

    assert [item.component for item in result.suggestions] == ["RobustScaler"]
    assert result.proposed_action == "change_preprocessing"
    assert result.guard_notes == []
