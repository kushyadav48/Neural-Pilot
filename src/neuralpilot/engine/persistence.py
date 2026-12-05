"""Persist complete fitted pipelines with joblib.

A saved object is a ``ModelBundle``: the fitted scikit-learn pipeline (preprocessing,
feature engineering and model together), the feature columns and class labels it
expects, the plan's measured metrics, the device it was fitted on and the seed.
Loading it back is enough to predict on new rows exactly as the run did.

Files are written atomically (temp file + ``os.replace``) so a crashed save can
never leave a half-written ``runs/models/<run_id>.joblib``.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from .. import config
from ..errors import ExecutionError

__all__ = [
    "ModelBundle",
    "SavedModel",
    "load_model",
    "model_path",
    "save_model",
    "serialized_size",
]

_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class ModelBundle:
    """Everything needed to reload and use a fitted model."""

    pipeline: Any
    run_id: str
    problem_type: str
    target_column: str
    feature_columns: list[str]
    primary_metric: str
    metrics: dict[str, float]
    model_family: str
    best_params: dict[str, Any] = field(default_factory=dict)
    class_labels: list[str] | None = None
    device: dict[str, Any] = field(default_factory=dict)
    seed: int = config.SEED
    metadata: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "problem_type": self.problem_type,
            "target_column": self.target_column,
            "feature_columns": list(self.feature_columns),
            "primary_metric": self.primary_metric,
            "metrics": dict(self.metrics),
            "model_family": self.model_family,
            "best_params": dict(self.best_params),
            "class_labels": list(self.class_labels or []),
            "device": dict(self.device),
            "seed": int(self.seed),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SavedModel:
    path: str
    bytes: int


def model_path(run_id: str, *, models_dir: str | Path | None = None) -> Path:
    """``runs/models/<run_id>.joblib`` (or an explicit directory)."""
    safe_id = str(run_id).strip()
    if not _SAFE_RUN_ID.match(safe_id):
        raise ExecutionError(
            f"run id '{run_id}' cannot be used as a model filename",
            details={"run_id": str(run_id)},
        )
    directory = Path(models_dir) if models_dir is not None else Path(config.MODELS_DIR)
    return directory / f"{safe_id}.joblib"


def save_model(
    bundle: ModelBundle, *, models_dir: str | Path | None = None
) -> SavedModel:
    """Atomically write ``bundle`` and return its path and size."""
    path = model_path(bundle.run_id, models_dir=models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        joblib.dump(bundle, temporary, compress=config.JOBLIB_COMPRESS)
        os.replace(temporary, path)
    except Exception as exc:  # noqa: BLE001 - surface the real cause
        temporary.unlink(missing_ok=True)
        raise ExecutionError(
            f"could not save the fitted model: {type(exc).__name__}: {exc}",
            details={"path": str(path)},
        ) from exc
    return SavedModel(path=str(path), bytes=int(path.stat().st_size))


def load_model(path: str | Path) -> ModelBundle:
    """Read a saved bundle, with a clear error when the file is missing."""
    resolved = Path(path)
    if not resolved.exists():
        raise ExecutionError(
            f"model file '{resolved}' does not exist", details={"path": str(resolved)}
        )
    try:
        bundle = joblib.load(resolved)
    except Exception as exc:  # noqa: BLE001
        raise ExecutionError(
            f"model file '{resolved}' could not be read: {type(exc).__name__}: {exc}",
            details={"path": str(resolved)},
        ) from exc
    if not isinstance(bundle, ModelBundle):
        raise ExecutionError(
            f"model file '{resolved}' does not contain a ModelBundle",
            details={"path": str(resolved)},
        )
    return bundle


def serialized_size(value: Any) -> int:
    """Uncompressed joblib size in bytes, for diagnostics before saving."""
    buffer = io.BytesIO()
    try:
        joblib.dump(value, buffer, compress=0)
        return int(buffer.tell())
    except Exception:  # noqa: BLE001 - size is diagnostic only
        return 0
