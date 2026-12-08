"""Part D: measured performance of profiling, training, tuning and inference.

The thresholds are deliberately generous budgets, not benchmarks: the audit
records the measured numbers, and a regression that blows past a budget fails the
test instead of passing silently.
"""

from __future__ import annotations

import time

from neuralpilot.engine import profiling, runner
from neuralpilot.engine.dataset_metadata import build_dataset_metadata
from neuralpilot.engine.loader import load_csv
from neuralpilot.schemas import PlanSpec, PreprocessingStep, TuningStrategy

SCALER = PreprocessingStep(category="scaler", component="StandardScaler")


def _plan(*, model: str = "LinearModel", tuner: str = "NoTuning", trials: int = 0) -> PlanSpec:
    return PlanSpec(
        preprocessing=[SCALER],
        model_family=model,
        tuning=TuningStrategy(component=tuner, n_trials=trials),
    )


def _settings(run_id: str) -> runner.ExecutionConfig:
    return runner.ExecutionConfig(
        run_id=run_id, prefer_gpu=False, explain=False, save_model=False
    )


def test_profiling_training_tuning_and_inference_budgets(large_dataset):
    # --- dataset profiling ---
    started = time.perf_counter()
    loaded = load_csv(large_dataset)
    profile = profiling.profile_dataset(loaded.frame, target_column="outcome")
    metadata = build_dataset_metadata(loaded, objective="predict the outcome")
    profiling_s = time.perf_counter() - started
    assert profile.n_rows == 6000
    assert metadata.meta_features.n_rows == 6000
    assert profiling_s < 15.0, f"profiling took {profiling_s:.2f}s"

    # --- training and inference ---
    started = time.perf_counter()
    linear = runner.run_plan(
        loaded.frame,
        _plan(),
        problem_type="regression",
        target_column="outcome",
        settings=_settings("perf-linear"),
    )
    training_s = time.perf_counter() - started
    assert training_s < 60.0, f"training took {training_s:.2f}s"
    assert linear.attempt.resources.train_s < 60.0
    assert linear.attempt.resources.latency_ms_per_1k < 5_000.0
    assert linear.attempt.resources.peak_rss_mb is None or (
        linear.attempt.resources.peak_rss_mb > 0
    )
    assert linear.attempt.resources.model_bytes

    # --- hyperparameter tuning (bounded search on a sample) ---
    sample = loaded.frame.sample(n=800, random_state=42).reset_index(drop=True)
    started = time.perf_counter()
    tuned = runner.run_plan(
        sample,
        _plan(model="RandomForest", tuner="OptunaRandom", trials=3),
        problem_type="regression",
        target_column="outcome",
        settings=_settings("perf-tuned"),
    )
    tuning_s = time.perf_counter() - started
    assert tuned.attempt.n_trials_completed == 3
    assert tuning_s < 120.0, f"tuning took {tuning_s:.2f}s"
    assert tuned.attempt.resources.hpo_s >= 0

    print(
        "PERF "
        f"profiling={profiling_s:.3f}s "
        f"training={training_s:.3f}s "
        f"hpo={tuning_s:.3f}s "
        f"latency_ms_per_1k={linear.attempt.resources.latency_ms_per_1k:.3f} "
        f"peak_rss_mb={linear.attempt.resources.peak_rss_mb} "
        f"model_bytes={linear.attempt.resources.model_bytes}"
    )
