"""Planning Agent: registry checks, refinement restriction and evidence."""

from __future__ import annotations

from neuralpilot import config
from neuralpilot.agents.planning_agent import generate_plan
from neuralpilot.schemas import AttemptSummary, PlanSpec, ReflectionOutput, RequirementSpec


def requirement() -> RequirementSpec:
    return RequirementSpec(
        target_column="churn",
        target_confidence=0.95,
        problem_type="classification",
        constraint_weights={"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        weight_confidence=0.9,
    )


def meta() -> dict:
    return {
        "n_rows": 1000,
        "n_cols": 3,
        "n_classes": 2,
        "missing_pct": 0.1,
        "categorical_ratio": 0.67,
        "columns": [
            {"name": "tenure", "dtype": "int64", "n_unique": 72, "is_categorical": False},
            {"name": "contract", "dtype": "object", "n_unique": 3, "is_categorical": True},
            {"name": "churn", "dtype": "object", "n_unique": 2, "is_categorical": True},
        ],
    }


def reply(**overrides) -> dict:
    data = {
        "preprocessing": [
            {
                "category": "encoder",
                "component": "OneHotEncoder",
                "params": {"handle_unknown": "ignore"},
                "rationale": "three categorical values are cheap to one-hot encode",
            },
            {
                "category": "scaler",
                "component": "StandardScaler",
                "params": {},
                "rationale": "tenure is numeric and roughly symmetric",
            },
        ],
        "feature_engineering": [],
        "model_family": "RandomForest",
        "tuning": {"component": "OptunaRandom", "n_trials": 10, "rationale": "small search"},
        "rationale": "small tabular dataset with two classes",
        "iteration": 1,
    }
    data.update(overrides)
    return data


def previous_plan() -> PlanSpec:
    return PlanSpec.model_validate(
        {
            "preprocessing": [
                {"category": "scaler", "component": "StandardScaler", "params": {}},
            ],
            "model_family": "RandomForest",
            "tuning": {"component": "OptunaRandom", "n_trials": 10},
        }
    )


def test_unregistered_requests_are_recorded_and_the_plan_is_kept(fake_caller):
    caller = fake_caller(
        reply(
            preprocessing=[
                {"category": "encoder", "component": "TargetEncoder"},
                {"category": "scaler", "component": "StandardScaler"},
            ],
            feature_engineering=[{"name": "SMOTE", "params": {}}],
            model_family="LightGBM",
        )
    )

    result = generate_plan(requirement(), meta(), llm=caller, iteration=1)

    assert result.plan.model_family == "LightGBM"
    assert [record.reason for record in result.unsupported] == ["not_in_registry"] * 3
    assert {record.requested for record in result.unsupported} == {
        "TargetEncoder",
        "SMOTE",
        "LightGBM",
    }
    assert all(record.source == "planner" for record in result.unsupported)
    assert any("will substitute" in note for note in result.notes)


def test_invalid_parameters_are_dropped_one_by_one_and_noted(fake_caller):
    caller = fake_caller(
        reply(
            preprocessing=[
                {
                    "category": "encoder",
                    "component": "OneHotEncoder",
                    "params": {
                        "bogus": 1,
                        "handle_unknown": "ignore",
                        "sparse_output": "yes",
                    },
                }
            ]
        )
    )

    result = generate_plan(requirement(), meta(), llm=caller)

    params = result.plan.preprocessing[0].params
    assert params == {"handle_unknown": "ignore"}
    assert any("'bogus' is not a OneHotEncoder parameter" in note for note in result.notes)
    assert any("'sparse_output' must be a boolean" in note for note in result.notes)


def test_the_trial_count_is_clamped_to_the_engine_cap(fake_caller):
    caller = fake_caller(reply(tuning={"component": "OptunaTPE", "n_trials": 5000}))

    result = generate_plan(requirement(), meta(), llm=caller)

    assert result.plan.tuning.n_trials == config.HPO_MAX_TRIALS
    assert any("clamped" in note for note in result.notes)


def test_a_refinement_changes_only_the_reflected_block(fake_caller):
    reflection = ReflectionOutput(
        weakest_block="hyperparameters",
        rationale="the CV spread is high",
        proposed_action="expand_search",
    )
    caller = fake_caller(
        reply(
            preprocessing=[{"category": "scaler", "component": "MinMaxScaler"}],
            model_family="XGBoost",
            tuning={"component": "OptunaTPE", "n_trials": 20},
        )
    )

    result = generate_plan(
        requirement(),
        meta(),
        llm=caller,
        previous_plan=previous_plan(),
        reflection=reflection,
        iteration=2,
    )

    assert result.plan.model_family == "RandomForest"
    assert result.plan.preprocessing[0].component == "StandardScaler"
    assert result.plan.tuning.component == "OptunaTPE"
    assert result.plan.iteration == 2
    assert any("'hyperparameters'" in note for note in result.notes)
    assert "Only the 'hyperparameters' block may change" in caller.prompts[0]


def test_evidence_ids_are_limited_to_the_retrieved_passages(fake_caller):
    caller = fake_caller(
        reply(evidence_ids=["doc-1", "doc-1", "doc-missing"])
    )

    result = generate_plan(
        requirement(),
        meta(),
        llm=caller,
        knowledge_passages=[{"id": "doc-1", "text": "Use class weights."}],
    )

    assert result.plan.evidence_ids == ["doc-1"]
    assert any("evidence" in note for note in result.notes)


def test_the_prompt_carries_meta_features_attempts_and_the_registry(fake_caller):
    attempt = AttemptSummary(
        signature="encoder=OneHotEncoder|model=RandomForest",
        iteration=1,
        model_family="RandomForest",
        preprocessing=["OneHotEncoder"],
        feature_engineering=[],
        tuning="OptunaRandom",
        primary_metric="f1_weighted",
        cv_mean=0.7,
        cv_std=0.05,
        composite_score=0.7,
    )
    caller = fake_caller(reply())

    generate_plan(
        requirement(),
        meta(),
        goal="predict churn",
        llm=caller,
        previous_attempts=[attempt],
    )

    prompt = caller.prompts[0]
    assert "predict churn" in prompt
    assert "Registry names the plan may use" in prompt
    assert "Attempts already measured" in prompt
    assert "encoder=OneHotEncoder|model=RandomForest" in prompt
    assert '"name": "tenure"' in prompt
    assert caller.metadata[0] == {"agent": "planning", "iteration": 1}
