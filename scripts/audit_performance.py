"""Measure the audited performance budgets on synthetic data.

Run with:

    uv run python scripts/audit_performance.py

It writes one temporary CSV, measures dataset profiling, model training,
hyperparameter tuning, inference latency and peak memory, then prints a JSON
record. Nothing is written to ``runs/``.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from neuralpilot.engine import profiling, runner
from neuralpilot.engine.dataset_metadata import build_dataset_metadata
from neuralpilot.engine.loader import load_csv
from neuralpilot.schemas import PlanSpec, PreprocessingStep, TuningStrategy


def _dataset(path: Path, rows: int = 5_000, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            f"feature_{index}": rng.normal(size=rows).round(6) for index in range(8)
        }
    )
    target = (
        3.0 * frame["feature_0"]
        - 1.5 * frame["feature_1"]
        + 0.4 * frame["feature_2"]
        + rng.normal(scale=0.1, size=rows)
    )
    frame["target"] = target.round(6)
    frame.to_csv(path, index=False)
    return path


def _settings(run_id: str) -> runner.ExecutionConfig:
    return runner.ExecutionConfig(
        run_id=run_id, prefer_gpu=False, explain=False, save_model=False
    )


def _plan(model: str = "LinearModel", tuner: str = "NoTuning", trials: int = 0) -> PlanSpec:
    return PlanSpec(
        preprocessing=[PreprocessingStep(category="scaler", component="StandardScaler")],
        model_family=model,
        tuning=TuningStrategy(component=tuner, n_trials=trials),
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        path = _dataset(Path(directory) / "audit.csv")

        started = time.perf_counter()
        loaded = load_csv(path)
        profile = profiling.profile_dataset(loaded.frame, target_column="target")
        metadata = build_dataset_metadata(loaded, objective="predict target")
        profiling_s = time.perf_counter() - started

        started = time.perf_counter()
        linear = runner.run_plan(
            loaded.frame,
            _plan(),
            problem_type="regression",
            target_column="target",
            settings=_settings("audit-linear"),
        )
        training_s = time.perf_counter() - started

        sample = loaded.frame.sample(n=1_000, random_state=42).reset_index(drop=True)
        started = time.perf_counter()
        tuned = runner.run_plan(
            sample,
            _plan(model="RandomForest", tuner="OptunaRandom", trials=5),
            problem_type="regression",
            target_column="target",
            settings=_settings("audit-tuned"),
        )
        tuning_s = time.perf_counter() - started

        record = {
            "dataset": {
                "rows": int(profile.n_rows),
                "columns": int(metadata.n_cols),
            },
            "profiling_seconds": round(profiling_s, 4),
            "training_seconds": round(training_s, 4),
            "training_reported_seconds": round(linear.attempt.resources.train_s, 4),
            "hpo_seconds": round(tuning_s, 4),
            "hpo_trials": int(tuned.attempt.n_trials_completed),
            "inference_ms_per_1k": round(
                float(linear.attempt.resources.latency_ms_per_1k), 4
            ),
            "peak_rss_mb": linear.attempt.resources.peak_rss_mb,
            "model_bytes": linear.attempt.resources.model_bytes,
            "holdout_r2": round(float(linear.holdout_metrics["r2"]), 4),
        }
        print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
