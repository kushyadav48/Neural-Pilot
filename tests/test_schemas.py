"""The shared Pydantic contracts: validation rules, defaults and round-trips.

These are the shapes the agents return and the engine consumes, so the suite
pins the rules the reference relies on: unsupported constraints are dropped (not
fatal), numeric limits reject text, and every model survives a dump/validate
round-trip before it can be checkpointed.
"""

import pytest
from pydantic import ValidationError

from neuralpilot.schemas import (
    AttemptResult,
    AttemptSummary,
    BestAttempt,
    BlockDiagnostics,
    Constraint,
    ConstraintWeights,
    DecisionOutput,
    ExecutionResult,
    FinalReport,
    IterationLog,
    MetricSummary,
    PlanSpec,
    PreprocessingStep,
    ReflectionOutput,
    RequirementSpec,
    ResourceUsage,
    RunHistoryEntry,
    SplitSpec,
    TuningStrategy,
    UnsupportedRecommendation,
    ValidationReport,
)


def metric(mean=0.8, std=0.02, folds=(0.78, 0.81, 0.81)) -> MetricSummary:
    return MetricSummary(mean=mean, std=std, folds=list(folds))


def attempt() -> AttemptResult:
    return AttemptResult(
        model_family="RandomForest",
        primary_metric="f1_weighted",
        cv={"f1_weighted": metric(), "accuracy": metric(0.85)},
        best_params={"model__n_estimators": 100},
        n_trials_completed=10,
        split=SplitSpec(strategy="stratified"),
        resources=ResourceUsage(train_s=1.5, hpo_s=0.5, latency_ms_per_1k=12.0, model_bytes=2048),
    )


def plan() -> PlanSpec:
    return PlanSpec(
        preprocessing=[PreprocessingStep(category="encoder", component="OneHotEncoder")],
        model_family="RandomForest",
        tuning=TuningStrategy(component="OptunaRandom", n_trials=10),
    )


def requirement() -> RequirementSpec:
    return RequirementSpec(
        target_column="churn",
        target_confidence=0.95,
        problem_type="classification",
        constraint_weights=ConstraintWeights(),
        weight_confidence=0.4,
    )


def summary() -> AttemptSummary:
    return AttemptSummary(
        signature="encoder=OneHotEncoder|model=RandomForest|tuner=OptunaRandom",
        iteration=2,
        model_family="RandomForest",
        preprocessing=["OneHotEncoder"],
        feature_engineering=[],
        tuning="OptunaRandom",
        primary_metric="f1_weighted",
        cv_mean=0.8,
        cv_std=0.02,
        composite_score=0.81,
    )


def validation() -> ValidationReport:
    return ValidationReport(
        composite_score=0.81,
        accuracy_norm=0.9,
        latency_norm=0.88,
        interp_norm=0.6,
        raw_metrics={"f1_weighted": 0.8},
        per_block_diagnostics=[BlockDiagnostics(block="model_family", duration_seconds=1.2)],
        primary_metric="f1_weighted",
        latency_ms_per_1k=12.0,
    )


# --- Requirement specification ---------------------------------------------------


def test_requirement_defaults_leave_optional_fields_empty():
    spec = requirement()
    assert spec.primary_metric is None
    assert spec.time_column is None and spec.group_column is None
    assert spec.constraints == [] and spec.assumptions == []


def test_requirement_rejects_confidence_outside_zero_to_one():
    with pytest.raises(ValidationError):
        RequirementSpec(
            target_column="churn",
            target_confidence=1.5,
            problem_type="classification",
            constraint_weights=ConstraintWeights(),
            weight_confidence=0.5,
        )


def test_requirement_drops_unsupported_constraints_and_records_an_assumption():
    spec = RequirementSpec.model_validate(
        {
            **requirement().model_dump(),
            "constraints": [
                {"name": "max_latency_ms_per_1k", "threshold": 50},
                {"name": "max_disk_gb", "threshold": 2},
                {"name": "interpretability", "threshold": "not-a-class"},
            ],
        }
    )
    assert [c.name for c in spec.constraints] == ["max_latency_ms_per_1k"]
    assert spec.constraints[0].threshold == 50
    assert spec.assumptions == ["ignored 2 unsupported constraint(s)"]


def test_requirement_keeps_constraints_it_already_validated():
    spec = requirement()
    spec.constraints = [Constraint(name="max_model_mb", threshold=20)]
    again = RequirementSpec.model_validate(spec.model_dump())
    assert again.constraints[0].threshold == 20


def test_numeric_constraints_need_a_number_and_interpretability_a_class():
    with pytest.raises(ValidationError, match="needs a numeric threshold"):
        Constraint(name="max_cv_std", threshold="low")
    with pytest.raises(ValidationError, match="interpretability threshold"):
        Constraint(name="interpretability", threshold=5)
    assert Constraint(name="interpretability", threshold="glass_box").kind == "hard"


def test_unknown_constraint_names_are_rejected_on_their_own():
    with pytest.raises(ValidationError):
        Constraint(name="max_disk_gb", threshold=1)


def test_constraint_weights_normalize_to_one():
    weights = ConstraintWeights(accuracy=2, latency=1, interpretability=1).normalized()
    assert (weights.accuracy, weights.latency, weights.interpretability) == pytest.approx(
        (0.5, 0.25, 0.25)
    )
    assert sum(weights.model_dump().values()) == pytest.approx(1.0)


def test_degenerate_constraint_weights_fall_back_to_the_defaults():
    weights = ConstraintWeights(accuracy=0, latency=0, interpretability=0).normalized()
    assert weights.model_dump() == {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15}


# --- Plans ----------------------------------------------------------------------


def test_plan_defaults_are_minimal_and_executable():
    spec = plan()
    assert spec.iteration == 1
    assert spec.feature_engineering == [] and spec.evidence_ids == []
    assert spec.tuning.component == "OptunaRandom"


def test_plan_rejects_an_unknown_preprocessing_category():
    with pytest.raises(ValidationError):
        PreprocessingStep(category="resampler", component="SMOTE")


def test_tuning_strategy_rejects_a_negative_trial_count():
    with pytest.raises(ValidationError):
        TuningStrategy(n_trials=-1)
    assert TuningStrategy().n_trials == 25


# --- Measured attempts ----------------------------------------------------------


def test_attempt_cv_score_reads_the_primary_metric():
    result = attempt()
    assert result.cv_score == pytest.approx(0.8)
    result.primary_metric = "accuracy"
    assert result.cv_score == pytest.approx(0.85)


def test_attempt_defaults_record_no_tuning_shortfall():
    result = attempt()
    assert result.hpo_stopped_reason is None and result.n_trials_completed == 10
    assert result.class_weight is None


def test_execution_result_defaults_are_optional():
    result = ExecutionResult(
        metrics={"f1_weighted": 0.8},
        latency_seconds=0.01,
        diagnostics=[BlockDiagnostics(block="preprocessing", duration_seconds=0.1)],
    )
    assert result.attempt is None and result.shap_summary is None
    assert result.fallbacks == [] and result.plan_adjustments == []


def test_validation_report_is_feasible_until_a_hard_constraint_fails():
    report = validation()
    assert report.feasible is True and report.constraint_results == []


# --- Reflection and decision ----------------------------------------------------


def test_reflection_parses_a_reply_that_only_names_the_block():
    reflection = ReflectionOutput(weakest_block="hyperparameters", rationale="CV std is high")
    assert reflection.proposed_action == "none"
    assert reflection.confidence == 0.5
    assert reflection.suggestions == [] and reflection.guard_notes == []


def test_reflection_enforces_its_enumerations_and_bounds():
    with pytest.raises(ValidationError):
        ReflectionOutput(weakest_block="data_quality", rationale="unknown block")
    with pytest.raises(ValidationError):
        ReflectionOutput(weakest_block="model_family", rationale="too sure", confidence=1.4)


def test_decision_contract_keeps_the_four_outcomes():
    assert DecisionOutput(decision="accept", rationale="ok").forced is False
    with pytest.raises(ValidationError):
        DecisionOutput(decision="retry", rationale="not an outcome")


# --- Iteration log and the best attempt -----------------------------------------


def test_iteration_log_defaults_describe_a_planner_run():
    log = IterationLog(
        iteration=1,
        plan_summary={"model_family": "RandomForest"},
        composite_score=0.8,
        accuracy_norm=0.9,
        latency_norm=0.8,
        interp_norm=0.6,
        weakest_block="hyperparameters",
        decision="refine",
        decision_rationale="re-tune",
    )
    assert log.plan_source == "planner" and log.signature == ""
    assert log.candidates == [] and log.plan_adjustments == []


def test_best_attempt_round_trips_through_json():
    best = BestAttempt(
        iteration=2, plan=plan(), summary=summary(), validation=validation(), attempt=attempt()
    )
    restored = BestAttempt.model_validate(best.model_dump(mode="json"))
    assert restored == best
    assert restored.summary.signature == summary().signature


# --- Final report ---------------------------------------------------------------


def _final_report_kwargs() -> dict:
    return {
        "run_id": "run-1",
        "dataset_name": "churn.csv",
        "target_column": "churn",
        "problem_type": "classification",
        "model_family": "RandomForest",
        "model_path": "runs/models/run-1.joblib",
        "primary_metric": "f1_weighted",
        "metrics": {"f1_weighted": 0.82},
        "holdout_metrics": {"f1_weighted": 0.82},
        "cv_metrics": {"f1_weighted": {"mean": 0.8, "std": 0.02}},
        "composite_score": 0.81,
        "best_iteration": 2,
        "best_signature": summary().signature,
        "best_hyperparameters": {"model__n_estimators": 100},
        "latency_ms_per_1k": 12.0,
        "resources": attempt().resources.model_dump(),
        "constraint_weights": {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        "acceptable": True,
        "feasible": True,
        "final_decision": "accept",
        "final_decision_rationale": "improved",
        "best_plan": plan().model_dump(),
        "reproducibility": {
            "seed": 42,
            "max_iterations": 5,
            "budget_s": 900.0,
            "code_version": "abc123",
            "lib_versions": {"scikit-learn": "1.9.1"},
            "dataset_fingerprint": "sha256:0",
        },
    }


def test_final_report_round_trips_and_fills_optional_blocks():
    report = FinalReport.model_validate(_final_report_kwargs())
    assert report.tuning.tuner is None and report.shap_summary is None
    assert report.reproducibility.note.startswith("LLM planning is not deterministic")
    assert report.run_history == [] and report.unsupported_recommendations == []
    assert FinalReport.model_validate(report.model_dump(mode="json")) == report


def test_final_report_requires_the_measured_and_decision_fields():
    kwargs = _final_report_kwargs()
    for field in ("reproducibility", "final_decision", "best_plan", "composite_score"):
        with pytest.raises(ValidationError):
            FinalReport.model_validate({k: v for k, v in kwargs.items() if k != field})


def test_run_history_entry_mirrors_its_iteration_log():
    log = IterationLog(
        iteration=3,
        plan_summary={"model_family": "XGBoost"},
        composite_score=0.9,
        accuracy_norm=0.95,
        latency_norm=0.7,
        interp_norm=0.4,
        weakest_block="model_family",
        decision="accept",
        decision_rationale="best so far",
        signature="sig-3",
        plan_source="deterministic_fallback",
        primary_metric="f1_weighted",
        cv_mean=0.88,
        cv_std=0.01,
        latency_ms_per_1k=9.5,
        decision_forced=True,
        candidates=[{"source": "planner"}],
    )
    entry = RunHistoryEntry.from_log(log)
    assert entry.iteration == 3 and entry.signature == "sig-3"
    assert entry.plan_source == "deterministic_fallback" and entry.decision_forced
    assert entry.candidates == [{"source": "planner"}]
    assert entry.model_dump() == {
        "iteration": 3,
        "plan_summary": {"model_family": "XGBoost"},
        "signature": "sig-3",
        "plan_source": "deterministic_fallback",
        "composite_score": 0.9,
        "primary_metric": "f1_weighted",
        "cv_mean": 0.88,
        "cv_std": 0.01,
        "latency_ms_per_1k": 9.5,
        "weakest_block": "model_family",
        "decision": "accept",
        "decision_rationale": "best so far",
        "decision_forced": True,
        "candidates": [{"source": "planner"}],
    }


def test_unsupported_recommendation_defaults_to_a_non_semantic_substitution():
    record = UnsupportedRecommendation(
        iteration=1,
        requested="LightGBM",
        category="model_family",
        source="planner",
        reason="not_in_registry",
        alternative_used="RandomForest",
    )
    assert record.semantic_change is False and record.context == {}
    with pytest.raises(ValidationError):
        UnsupportedRecommendation(
            iteration=1,
            requested="LightGBM",
            category="model_family",
            source="planner",
            reason="too_slow",
        )
