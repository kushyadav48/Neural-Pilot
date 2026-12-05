"""End-to-end execution of a verified plan, independent of any LLM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuralpilot.engine import persistence, preprocessing, runner
from neuralpilot.errors import InvalidPlanError, InvalidTargetError
from neuralpilot.schemas import (
    FeatureEngineeringStep,
    PlanSpec,
    PreprocessingStep,
    SplitSpec,
    TuningStrategy,
)

ENCODER = PreprocessingStep(category="encoder", component="OneHotEncoder")
SCALER = PreprocessingStep(category="scaler", component="StandardScaler")


def _classification_plan(**overrides) -> PlanSpec:
    values = {
        "preprocessing": [ENCODER, SCALER],
        "feature_engineering": [FeatureEngineeringStep(name="SelectKBest", params={"k": 6})],
        "model_family": "LinearModel",
        "tuning": TuningStrategy(component="NoTuning", n_trials=0),
    }
    values.update(overrides)
    return PlanSpec(**values)


def _settings(run_id: str, **overrides) -> runner.ExecutionConfig:
    values = {"run_id": run_id, "prefer_gpu": False, "explain": True}
    values.update(overrides)
    return runner.ExecutionConfig(**values)


def test_classification_attempt_runs_end_to_end(exec_classification_frame):
    verification_fallback = {
        "category": "scaler",
        "requested": "MagicScaler",
        "selected": "StandardScaler",
        "reason": "requested scaler is not in the registry",
    }
    outcome = runner.run_plan(
        exec_classification_frame,
        _classification_plan(),
        problem_type="classification",
        target_column="converted",
        settings=_settings("run-cls", drop_columns=("target_copy",)),
        fallbacks=[verification_fallback],
    )

    assert verification_fallback in outcome.result.fallbacks
    assert outcome.primary_metric == "f1_weighted"
    assert outcome.holdout_metrics["accuracy"] > 0.6
    assert set(outcome.cv_metrics) >= {"accuracy", "f1_weighted", "f1_macro"}
    assert outcome.attempt.model_family == "LinearModel"
    assert outcome.attempt.cv["f1_weighted"].folds
    assert "target_copy" in outcome.dataset.dropped_columns
    assert "target_copy" not in outcome.feature_columns
    assert outcome.attempt.resources.model_bytes and outcome.attempt.resources.model_bytes > 0


def test_saved_bundle_reproduces_predictions(exec_classification_frame):
    outcome = runner.run_plan(
        exec_classification_frame,
        _classification_plan(),
        problem_type="classification",
        target_column="converted",
        settings=_settings("run-bundle", drop_columns=("target_copy",)),
    )

    assert outcome.model_path is not None
    assert Path(outcome.model_path).exists()
    assert Path(outcome.model_path).name == "run-bundle.joblib"

    bundle = persistence.load_model(outcome.model_path)
    assert bundle.feature_columns == outcome.feature_columns
    assert bundle.primary_metric == "f1_weighted"
    assert bundle.class_labels == ["no", "yes"]

    features = preprocessing.transform_columns(
        outcome.dataset.features,
        datetime_columns=outcome.dataset.datetime_columns,
    ).frame
    holdout = features.iloc[outcome.split.test_index].reset_index(drop=True)
    assert np.array_equal(
        bundle.pipeline.predict(holdout), outcome.pipeline.predict(holdout)
    )


def test_diagnostics_record_every_stage_and_setting(exec_classification_frame):
    outcome = runner.run_plan(
        exec_classification_frame,
        _classification_plan(),
        problem_type="classification",
        target_column="converted",
        settings=_settings("run-diagnostics", drop_columns=("target_copy",)),
    )
    diagnostics = outcome.diagnostics

    stages = [stage.name for stage in diagnostics.stages]
    assert stages[0] == "data_loading"
    assert stages[-1] == "persistence"
    for expected in (
        "splitting",
        "preprocessing",
        "feature_engineering",
        "model_factory",
        "tuning",
        "cross_validation",
        "final_fit",
        "holdout_evaluation",
        "explainability",
    ):
        assert expected in stages
    assert diagnostics.status == "succeeded"
    assert diagnostics.model_family == "LinearModel"
    assert diagnostics.seed == 42
    assert diagnostics.device["xgboost_device"] == "cpu"
    assert diagnostics.training["n_train_rows"] > 0
    assert diagnostics.training["params"]
    assert diagnostics.metrics == outcome.holdout_metrics
    assert diagnostics.libraries
    assert all(stage.error is None for stage in diagnostics.stages)


def test_explanation_is_produced_when_requested(exec_classification_frame):
    outcome = runner.run_plan(
        exec_classification_frame,
        _classification_plan(),
        problem_type="classification",
        target_column="converted",
        settings=_settings("run-shap", drop_columns=("target_copy",), explain=True),
    )

    assert outcome.explanation is not None
    assert outcome.result.shap_summary is not None
    assert outcome.result.shap_summary["top_features"]


def test_explanation_is_skipped_when_not_requested(exec_classification_frame):
    outcome = runner.run_plan(
        exec_classification_frame,
        _classification_plan(),
        problem_type="classification",
        target_column="converted",
        settings=_settings("run-no-shap", drop_columns=("target_copy",), explain=False),
    )

    assert outcome.explanation is None
    assert outcome.result.shap_summary is None
    assert "explainability" not in [stage.name for stage in outcome.diagnostics.stages]


def test_regression_with_hpo_produces_tuned_parameters(exec_regression_frame):
    plan = PlanSpec(
        preprocessing=[PreprocessingStep(category="encoder", component="OrdinalEncoder")],
        model_family="RandomForest",
        tuning=TuningStrategy(component="OptunaRandom", n_trials=3),
    )
    outcome = runner.run_plan(
        exec_regression_frame,
        plan,
        problem_type="regression",
        target_column="yield_kg",
        settings=_settings("run-reg", explain=False),
    )

    assert outcome.primary_metric == "r2"
    assert outcome.holdout_metrics["r2"] > 0.5
    assert outcome.attempt.n_trials_completed == 3
    assert outcome.attempt.hpo_stopped_reason == "complete"
    assert outcome.best_params
    assert outcome.attempt.hpo_rows and outcome.attempt.hpo_rows > 0


def test_imbalanced_target_switches_metric_and_class_weight():
    rng = np.random.default_rng(31)
    frame = pd.DataFrame(
        {
            "signal": rng.normal(size=200),
            "noise": rng.normal(size=200),
            "outcome": ["common"] * 190 + ["rare"] * 10,
        }
    )
    plan = PlanSpec(
        preprocessing=[PreprocessingStep(category="scaler", component="StandardScaler")],
        model_family="LinearModel",
        tuning=TuningStrategy(component="NoTuning", n_trials=0),
    )
    outcome = runner.run_plan(
        frame,
        plan,
        problem_type="classification",
        target_column="outcome",
        settings=_settings("run-imbalanced", explain=False),
    )

    assert outcome.primary_metric == "f1_macro"
    assert outcome.attempt.class_weight == "balanced"


def test_time_split_is_used_when_requested(exec_ordered_frame):
    spec = SplitSpec(
        strategy="time",
        test_size=0.2,
        n_folds=3,
        seed=5,
        time_column="when",
    )
    plan = PlanSpec(
        preprocessing=[PreprocessingStep(category="scaler", component="StandardScaler")],
        model_family="LinearModel",
        tuning=TuningStrategy(component="NoTuning", n_trials=0),
    )
    outcome = runner.run_plan(
        exec_ordered_frame,
        plan,
        problem_type="regression",
        target_column="value",
        settings=_settings("run-time", split=spec, explain=False),
    )

    assert outcome.split.strategy == "time"
    assert outcome.split.integrity["time_violations"] == 0
    times = exec_ordered_frame["when"].to_numpy()
    assert times[outcome.split.train_index].max() < times[outcome.split.test_index].min()


def test_group_split_is_used_when_requested(exec_ordered_frame):
    spec = SplitSpec(
        strategy="group",
        test_size=0.25,
        n_folds=3,
        seed=6,
        group_column="account",
    )
    plan = PlanSpec(
        preprocessing=[PreprocessingStep(category="scaler", component="StandardScaler")],
        model_family="LinearModel",
        tuning=TuningStrategy(component="NoTuning", n_trials=0),
    )
    outcome = runner.run_plan(
        exec_ordered_frame,
        plan,
        problem_type="regression",
        target_column="value",
        settings=_settings("run-group", split=spec, explain=False),
    )

    assert outcome.split.strategy == "group"
    assert outcome.split.integrity["groups_shared"] == 0


def test_two_identical_runs_are_reproducible(exec_regression_frame):
    plan = PlanSpec(
        preprocessing=[PreprocessingStep(category="scaler", component="StandardScaler")],
        model_family="RandomForest",
        tuning=TuningStrategy(component="NoTuning", n_trials=0),
    )
    first = runner.run_plan(
        exec_regression_frame,
        plan,
        problem_type="regression",
        target_column="yield_kg",
        settings=_settings("run-repro-a", explain=False),
    )
    second = runner.run_plan(
        exec_regression_frame,
        plan,
        problem_type="regression",
        target_column="yield_kg",
        settings=_settings("run-repro-b", explain=False),
    )

    assert first.holdout_metrics == pytest.approx(second.holdout_metrics, abs=1e-9)
    assert first.split.train_index.tolist() == second.split.train_index.tolist()
    assert first.split.cv_folds[0][1].tolist() == second.split.cv_folds[0][1].tolist()


def test_failed_execution_keeps_complete_diagnostics(exec_classification_frame):
    with pytest.raises(InvalidTargetError) as info:
        runner.run_plan(
            exec_classification_frame,
            _classification_plan(),
            problem_type="classification",
            target_column="not_a_column",
            settings=_settings("run-fail"),
        )

    diagnostics = info.value.details["diagnostics"]
    assert diagnostics["status"] == "failed"
    assert diagnostics["run_id"] == "run-fail"
    assert diagnostics["errors"]
    assert diagnostics["stages"][0]["name"] == "data_loading"
    assert diagnostics["stages"][0]["error"]


def test_invalid_feature_engineering_fails_loudly(exec_classification_frame):
    plan = _classification_plan(
        feature_engineering=[FeatureEngineeringStep(name="PCA", params={"n_components": -1})]
    )
    with pytest.raises(InvalidPlanError) as info:
        runner.run_plan(
            exec_classification_frame,
            plan,
            problem_type="classification",
            target_column="converted",
            settings=_settings("run-invalid-fe", drop_columns=("target_copy",)),
        )

    diagnostics = info.value.details["diagnostics"]
    assert diagnostics["status"] == "failed"
    assert any(stage["name"] == "feature_engineering" for stage in diagnostics["stages"])
