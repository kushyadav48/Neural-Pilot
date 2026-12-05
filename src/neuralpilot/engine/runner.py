"""Execute one verified plan end to end and return measured evidence.

``run_plan`` is the only public entry point. It composes the other engine modules
in pipeline order and records every stage:

    load -> split -> preprocess -> feature engineering -> build -> tune
         -> cross-validate -> final fit -> holdout -> explain -> persist

Contract:
- the holdout never participates in fitting, tuning or preprocessing statistics;
- feature engineering and preprocessing live in the fitted pipeline, so saving
  and reloading reproduces predictions exactly;
- the primary metric and the class-weight decision are deterministic functions
  of the training target;
- a GPU fit that fails is retrained on CPU and recorded as a fallback;
- any error is re-raised with the complete diagnostics attached, never swallowed.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .. import config, registry
from ..errors import ExecutionError, NeuralPilotError, TrainingError
from ..schemas import (
    AttemptResult,
    ExecutionResult,
    MetricSummary,
    PlanSpec,
    ProblemType,
    ResourceUsage,
    SplitSpec,
)
from . import (
    evaluation,
    explainability,
    model_factory,
    persistence,
    preprocessing,
    splits,
    training,
)
from .data_loading import ExecutionDataset, prepare_execution_dataset
from .diagnostics import DiagnosticRecorder, ExecutionDiagnostics
from .feature_engineering import (
    build_feature_engineering,
    collect_feature_engineering_notes,
)
from .hpo import HpoOutcome, optimize

__all__ = ["ExecutionConfig", "ExecutionOutcome", "run_plan"]


@dataclass
class ExecutionConfig:
    """Settings that are not part of the plan (identifiers, seeds, budgets)."""

    run_id: str
    seed: int = config.SEED
    split: SplitSpec | None = None
    prefer_gpu: bool | None = None
    explain: bool = False
    interpretability_required: bool = False
    save_model: bool = True
    models_dir: str | Path | None = None
    drop_columns: tuple[str, ...] = ()
    warm_start_params: dict[str, Any] = field(default_factory=dict)
    hpo_timeout_s: float | None = None
    hpo_max_rows: int | None = None
    latency_repeats: int = config.LATENCY_REPEATS


@dataclass
class ExecutionOutcome:
    """The fitted pipeline and every measured fact about producing it."""

    result: ExecutionResult
    attempt: AttemptResult
    pipeline: Any
    dataset: ExecutionDataset
    split: splits.DatasetSplit
    cv_metrics: dict[str, MetricSummary]
    holdout_metrics: dict[str, float]
    primary_metric: str
    best_params: dict[str, Any]
    device: dict[str, Any]
    diagnostics: ExecutionDiagnostics
    explanation: explainability.ShapExplanation | None = None
    model_path: str | None = None
    notes: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)


def run_plan(
    frame: pd.DataFrame,
    plan: PlanSpec,
    *,
    problem_type: ProblemType,
    target_column: str,
    settings: ExecutionConfig,
    fallbacks: Sequence[dict[str, Any]] | None = None,
) -> ExecutionOutcome:
    """Execute ``plan`` on ``frame`` and return its measured outcome."""
    recorder = DiagnosticRecorder(settings.run_id, seed=settings.seed)
    try:
        return _run(
            frame,
            plan,
            problem_type=problem_type,
            target_column=target_column,
            settings=settings,
            recorder=recorder,
            fallbacks=list(fallbacks or []),
        )
    except Exception as exc:
        diagnostics = recorder.fail(exc)
        payload = {"run_id": settings.run_id, "diagnostics": diagnostics.model_dump()}
        if isinstance(exc, NeuralPilotError):
            exc.details.update(payload)
            raise
        raise ExecutionError(
            f"execution failed: {type(exc).__name__}: {exc}", details=payload
        ) from exc


def _run(
    frame: pd.DataFrame,
    plan: PlanSpec,
    *,
    problem_type: ProblemType,
    target_column: str,
    settings: ExecutionConfig,
    recorder: DiagnosticRecorder,
    fallbacks: list[dict[str, Any]],
) -> ExecutionOutcome:
    started = time.perf_counter()
    notes: list[str] = []

    def note(message: str) -> None:
        notes.append(message)
        recorder.note(message)

    for record in fallbacks:
        recorder.fallback(record)

    registry.get_component("model_family", plan.model_family)

    # --- data loading ---------------------------------------------------------
    with recorder.stage("data_loading") as stage:
        dataset = prepare_execution_dataset(
            frame,
            target_column=target_column,
            problem_type=problem_type,
            drop_columns=settings.drop_columns,
        )
        stage.details.update(dataset.describe())
        for message in dataset.notes:
            note(message)

    target = dataset.target
    split_spec = settings.split or SplitSpec(
        strategy="stratified" if problem_type == "classification" else "random",
        test_size=config.HOLDOUT_FRACTION,
        n_folds=config.CV_FOLDS,
        seed=settings.seed,
    )
    groups = _aligned_column(frame, dataset, split_spec.group_column)
    time_values = _aligned_column(frame, dataset, split_spec.time_column)

    # --- splitting ------------------------------------------------------------
    with recorder.stage("splitting") as stage:
        split = splits.split_dataset(
            target,
            split_spec,
            problem_type=problem_type,
            groups=groups,
            time_values=time_values,
        )
        splits.assert_clean_split(split)
        stage.details.update(split.describe())
        for message in split.notes:
            note(message)

    train_index = split.train_index
    test_index = split.test_index
    y_train = target.iloc[train_index].reset_index(drop=True)
    y_test = target.iloc[test_index].reset_index(drop=True)

    primary_metric = evaluation.resolve_primary_metric(
        problem_type,
        class_distribution={
            str(label): int(count) for label, count in y_train.value_counts().items()
        },
    )
    class_weight = model_factory.resolve_class_weight(y_train, problem_type)
    counts = model_factory.class_counts(y_train) if class_weight else None
    axis = evaluation.metric_direction(primary_metric)

    # --- preprocessing --------------------------------------------------------
    with recorder.stage("preprocessing") as stage:
        transformed = preprocessing.transform_columns(
            dataset.features, datetime_columns=dataset.datetime_columns
        )
        features = transformed.frame
        preprocessor = preprocessing.build_preprocessor(features, plan.preprocessing)
        layout = preprocessing.describe_preprocessing(features, plan.preprocessing)
        stage.details.update(layout)
        stage.details["transformations"] = dict(transformed.transformed)
        for message in transformed.notes:
            note(message)
        for message in layout["notes"]:
            note(message)

    features_train = features.iloc[train_index].reset_index(drop=True)
    features_test = features.iloc[test_index].reset_index(drop=True)

    # --- feature engineering --------------------------------------------------
    with recorder.stage("feature_engineering") as stage:
        feature_build = build_feature_engineering(
            plan.feature_engineering, problem_type=problem_type
        )
        stage.details["steps"] = list(feature_build.steps)
        stage.details["notes"] = list(feature_build.notes)
        for message in feature_build.notes:
            note(message)

    # --- device and model construction ---------------------------------------
    with recorder.stage("model_factory") as stage:
        device = model_factory.detect_device(settings.prefer_gpu)
        stage.details.update(device.to_dict())

        def build_pipeline(
            params: dict[str, Any] | None = None, *, force_cpu: bool = False
        ) -> tuple[Pipeline, model_factory.ModelBuild]:
            model_device = model_factory.detect_device(False) if force_cpu else device
            build = model_factory.build_model(
                plan.model_family,
                problem_type,
                params=params or {},
                device=model_device,
                seed=settings.seed,
                class_weight=class_weight,
                class_counts=counts,
            )
            steps: list[tuple[str, Any]] = [("preprocess", clone(preprocessor))]
            if feature_build.pipeline is not None:
                steps.append(("feature_engineering", clone(feature_build.pipeline)))
            steps.append(("model", build.estimator))
            return Pipeline(steps), build

        _, probe = build_pipeline()
        stage.details["initial_params"] = dict(probe.effective_params)
        stage.details["class_weight"] = class_weight
        stage.details["notes"] = list(probe.notes)
        for message in probe.notes:
            note(message)

    recorder.configure(
        model_family=plan.model_family,
        device=device.to_dict(),
        components={
            "encoder": layout["encoder"],
            "scaler": layout["scaler"],
            "model_family": plan.model_family,
            "tuner": plan.tuning.component,
            "feature_engineering": [step["name"] for step in feature_build.steps],
            "primary_metric": primary_metric,
            "split_strategy": split.strategy,
        },
    )

    # --- hyperparameter search ------------------------------------------------
    with recorder.stage("tuning") as stage:
        hpo, folds_used, hpo_rows = _tune(
            plan,
            features=features,
            target=target,
            train_index=train_index,
            split_spec=split_spec,
            split=split,
            groups=groups,
            time_values=time_values,
            problem_type=problem_type,
            primary_metric=primary_metric,
            direction=axis,
            settings=settings,
            build_pipeline=build_pipeline,
        )
        stage.details.update(hpo.describe())
        stage.details["hpo_rows"] = hpo_rows
        stage.details["cv_folds"] = folds_used
        for message in hpo.notes:
            note(message)
        for failure in hpo.failures[-3:]:
            stage.details.setdefault("failures", []).append(failure)
        best_params = dict(hpo.best_params)

    # --- cross-validation of the chosen parameters ---------------------------
    with recorder.stage("cross_validation") as stage:
        cv_metrics = evaluation.cross_validate_pipeline(
            lambda: build_pipeline(best_params)[0],
            features_train,
            y_train,
            split.cv_folds,
            problem_type=problem_type,
        )
        stage.details["cv"] = {
            name: summary.model_dump() for name, summary in cv_metrics.items()
        }
        stage.details["primary_metric"] = primary_metric
        if primary_metric not in cv_metrics:
            note(f"primary metric '{primary_metric}' could not be computed on every CV fold")

    # --- final fit -----------------------------------------------------------
    with recorder.stage("final_fit") as stage:
        final_pipeline, final_build = build_pipeline(best_params)
        fit = training.fit_pipeline(
            final_pipeline,
            features_train,
            y_train,
            device=device.to_dict(),
            cpu_rebuilder=lambda: build_pipeline(best_params, force_cpu=True)[0],
            context={
                "model_family": plan.model_family,
                "params": best_params,
                "class_weight": class_weight,
            },
        )
        stage.details.update(fit.describe)
        stage.details["n_train_rows"] = int(len(features_train))
        stage.details["n_input_features"] = int(features_train.shape[1])
        stage.details["params"] = dict(final_build.effective_params)
        for message in fit.notes:
            note(message)
        if fit.gpu_fallback:
            recorder.fallback(
                {
                    "category": "device",
                    "requested": "gpu",
                    "selected": "cpu",
                    "reason": fit.notes[0] if fit.notes else "GPU fit failed",
                }
            )
        fitted_feature_engineering = fit.pipeline.named_steps.get("feature_engineering")
        for message in collect_feature_engineering_notes(fitted_feature_engineering):
            note(message)
            stage.details.setdefault("feature_engineering_notes", []).append(message)

    recorder.configure(
        device=fit.device or device.to_dict(),
        training={
            "params": dict(best_params) or dict(final_build.effective_params),
            "class_weight": class_weight,
            "n_train_rows": int(len(features_train)),
            "n_input_features": int(features_train.shape[1]),
            "n_output_features": _output_width(fit.pipeline, features_train),
            "duration_s": fit.duration_s,
        },
    )

    # --- holdout evaluation --------------------------------------------------
    with recorder.stage("holdout_evaluation") as stage:
        holdout_metrics = evaluation.evaluate_fitted(
            fit.pipeline, features_test, y_test, problem_type=problem_type
        )
        latency = evaluation.latency_ms_per_1k(
            fit.pipeline, features_test, repeats=settings.latency_repeats
        )
        stage.details["holdout_metrics"] = dict(holdout_metrics)
        stage.details["latency_ms_per_1k"] = latency
        stage.details["n_test_rows"] = int(len(features_test))
        stage.details["primary_metric"] = primary_metric
        if primary_metric not in holdout_metrics:
            note(f"primary metric '{primary_metric}' is undefined on the holdout")

    # --- explainability ------------------------------------------------------
    explanation: explainability.ShapExplanation | None = None
    if settings.explain or settings.interpretability_required:
        with recorder.stage("explainability") as stage:
            if not config.SHAP_ENABLED:
                stage.details["skipped"] = "SHAP is disabled by configuration"
                note("explainability was requested but SHAP is disabled by configuration")
            else:
                explanation = explainability.explain_pipeline(
                    fit.pipeline,
                    features_test,
                    problem_type=problem_type,
                    seed=settings.seed,
                )
                stage.details.update(
                    explanation.to_summary()
                    or {"available": False, "error": explanation.error}
                )
                if explanation.error:
                    stage.details["error"] = explanation.error

    # --- persistence ---------------------------------------------------------
    model_bytes: int | None = None
    model_path: str | None = None
    with recorder.stage("persistence") as stage:
        if settings.save_model:
            bundle = persistence.ModelBundle(
                pipeline=fit.pipeline,
                run_id=settings.run_id,
                problem_type=problem_type,
                target_column=target_column,
                feature_columns=list(dataset.feature_columns),
                primary_metric=primary_metric,
                metrics=dict(holdout_metrics),
                model_family=plan.model_family,
                best_params=dict(best_params),
                class_labels=dataset.class_labels,
                device=dict(fit.device or device.to_dict()),
                seed=settings.seed,
                metadata={
                    "cv_metrics": {
                        name: summary.model_dump() for name, summary in cv_metrics.items()
                    },
                    "split": split.describe(),
                    "dropped_columns": dict(dataset.dropped_columns),
                },
            )
            saved = persistence.save_model(bundle, models_dir=settings.models_dir)
            model_path = saved.path
            model_bytes = saved.bytes
            stage.details.update({"path": saved.path, "bytes": saved.bytes})
        else:
            model_bytes = persistence.serialized_size(fit.pipeline)
            stage.details["skipped"] = "model saving is disabled for this attempt"

    diagnostics = recorder.finish(status="succeeded", metrics=holdout_metrics)
    attempt = AttemptResult(
        model_family=plan.model_family,
        primary_metric=primary_metric,
        cv=cv_metrics,
        best_params=dict(best_params),
        n_trials_completed=hpo.n_trials_completed,
        hpo_stopped_reason=hpo.stopped_reason,
        hpo_rows=hpo_rows,
        class_weight=class_weight,
        split=split.spec,
        resources=ResourceUsage(
            train_s=float(fit.duration_s),
            hpo_s=float(hpo.duration_s),
            peak_rss_mb=training.measure_peak_rss_mb(),
            latency_ms_per_1k=float(latency),
            model_bytes=model_bytes,
        ),
    )
    result = ExecutionResult(
        metrics=dict(holdout_metrics),
        latency_seconds=float(time.perf_counter() - started),
        diagnostics=diagnostics.to_block_diagnostics(),
        shap_summary=explanation.to_summary() if explanation is not None else None,
        fallbacks=list(diagnostics.fallbacks),
        attempt=attempt,
        plan_adjustments=list(notes),
    )
    return ExecutionOutcome(
        result=result,
        attempt=attempt,
        pipeline=fit.pipeline,
        dataset=dataset,
        split=split,
        cv_metrics=cv_metrics,
        holdout_metrics=holdout_metrics,
        primary_metric=primary_metric,
        best_params=dict(best_params),
        device=dict(fit.device or device.to_dict()),
        diagnostics=diagnostics,
        explanation=explanation,
        model_path=model_path,
        notes=notes,
        feature_columns=list(dataset.feature_columns),
    )


# --- Helpers --------------------------------------------------------------------


def _tune(
    plan: PlanSpec,
    *,
    features: pd.DataFrame,
    target: pd.Series,
    train_index: np.ndarray,
    split_spec: SplitSpec,
    split: splits.DatasetSplit,
    groups: Sequence[Any] | None,
    time_values: Sequence[Any] | None,
    problem_type: ProblemType,
    primary_metric: str,
    direction: str,
    settings: ExecutionConfig,
    build_pipeline,
) -> tuple[HpoOutcome, int, int | None]:
    tuner = plan.tuning.component
    if tuner == "NoTuning" or int(plan.tuning.n_trials) <= 0:
        return HpoOutcome(n_trials_requested=int(plan.tuning.n_trials)), split.n_folds, None

    max_rows = settings.hpo_max_rows or split_spec.hpo_max_rows or config.HPO_MAX_ROWS
    positions, sampled = splits.subsample_train_positions(
        target,
        train_index,
        max_rows=max_rows,
        seed=settings.seed,
        problem_type=problem_type,
    )
    folds = splits.cross_validation_folds(
        target,
        positions,
        split_spec,
        problem_type=problem_type,
        groups=groups,
        time_values=time_values,
        active_strategy=split.strategy,
    )
    if not folds:
        raise TrainingError(
            "no cross-validation fold could be built for tuning",
            details={"hpo_rows": int(len(positions))},
        )
    features_hpo = features.iloc[positions].reset_index(drop=True)
    target_hpo = target.iloc[positions].reset_index(drop=True)

    def evaluate_params(params: dict[str, Any], trial_number: int) -> float:
        fold_scores: list[float] = []
        for fold_train, fold_val in folds:
            pipeline, _ = build_pipeline(params)
            pipeline.fit(
                features_hpo.iloc[fold_train].reset_index(drop=True),
                target_hpo.iloc[fold_train].reset_index(drop=True),
            )
            predictions = pipeline.predict(
                features_hpo.iloc[fold_val].reset_index(drop=True)
            )
            scores = evaluation.predict_scores(
                pipeline,
                features_hpo.iloc[fold_val].reset_index(drop=True),
                problem_type,
            )
            metrics = evaluation.compute_metrics(
                target_hpo.iloc[fold_val].to_numpy(),
                predictions,
                problem_type=problem_type,
                y_score=scores,
            )
            if primary_metric not in metrics:
                raise TrainingError(
                    f"primary metric '{primary_metric}' is undefined in trial "
                    f"{trial_number}, fold {len(fold_scores) + 1}",
                    details={"trial": trial_number, "params": params},
                )
            fold_scores.append(metrics[primary_metric])
        return float(np.mean(fold_scores))

    outcome = optimize(
        evaluate_params,
        family=plan.model_family,
        tuner=tuner,
        n_trials=plan.tuning.n_trials,
        timeout_s=settings.hpo_timeout_s,
        seed=settings.seed,
        direction=direction,
        warm_start=settings.warm_start_params,
    )
    return outcome, len(folds), int(len(positions)) if sampled else int(len(train_index))


def _aligned_column(
    frame: pd.DataFrame, dataset: ExecutionDataset, column: str | None
) -> Any | None:
    if not column or column not in frame.columns:
        return None
    return frame[column].to_numpy()[dataset.row_positions]


def _output_width(pipeline: Pipeline, features: pd.DataFrame) -> int | None:
    try:
        transformer = pipeline[:-1]
        matrix = transformer.transform(features.iloc[:1])
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        return int(np.asarray(matrix).shape[1])
    except Exception:  # noqa: BLE001 - width is diagnostic only
        return None
