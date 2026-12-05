"""Model construction for the registry's six families, on CPU or CUDA.

The family name and hyperparameters must already be registry-resolved; this
module adds only execution settings: fixed seeds, job count, class weighting and
the device each library understands.

GPU support is opt-in per library and always paired with a CPU path:

- XGBoost: ``device="cuda"`` + ``tree_method="hist"`` when ``USE_CUDA`` is built
  in; otherwise CPU.
- CatBoost: ``task_type="GPU"`` when a CUDA device is visible; otherwise CPU.

A GPU device can still fail at fit time (driver mismatch, unsupported
parameter), so ``training.fit_pipeline`` retries on CPU and records the fallback.

Determinism: every estimator that accepts ``random_state``/``random_seed`` is
seeded, and CatBoost is told not to write training artefacts. Seeded fits are
reproducible; with thread-parallel aggregation (``NEURALPILOT_N_JOBS=-1``, the
default) predictions can differ in the last floating-point bits, so set
``NEURALPILOT_N_JOBS=1`` when bitwise-identical output is required.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .. import config, registry
from ..errors import InvalidPlanError
from ..schemas import ProblemType

__all__ = [
    "DeviceInfo",
    "ModelBuild",
    "build_model",
    "detect_device",
    "imbalance_ratio",
    "resolve_class_weight",
]


@dataclass(frozen=True)
class DeviceInfo:
    """What each library will use, and why."""

    gpu_requested: bool
    xgboost_device: str  # "cuda" | "cpu"
    catboost_task_type: str  # "GPU" | "CPU"
    xgboost_cuda: bool
    catboost_gpu: bool
    reason: str

    @property
    def gpu_available(self) -> bool:
        return self.xgboost_cuda or self.catboost_gpu

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_requested": self.gpu_requested,
            "gpu_available": self.gpu_available,
            "xgboost_device": self.xgboost_device,
            "catboost_task_type": self.catboost_task_type,
            "xgboost_cuda": self.xgboost_cuda,
            "catboost_gpu": self.catboost_gpu,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ModelBuild:
    """A constructed estimator plus the settings that were applied to it."""

    estimator: Any
    family: str
    problem_type: ProblemType
    effective_params: dict[str, Any]
    device: DeviceInfo
    class_weight: str | None = None
    notes: list[str] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {
            "model_family": self.family,
            "problem_type": self.problem_type,
            "params": dict(self.effective_params),
            "class_weight": self.class_weight,
            "device": self.device.to_dict(),
            "notes": list(self.notes),
        }


def detect_device(prefer_gpu: bool | None = None) -> DeviceInfo:
    """Inspect the installed XGBoost/CatBoost builds for CUDA support.

    The check never raises: a missing library or a probe failure is just "no GPU"
    with the reason recorded.
    """
    enabled = config.GPU_ENABLED if prefer_gpu is None else bool(prefer_gpu)
    if not enabled:
        return DeviceInfo(
            gpu_requested=False,
            xgboost_device="cpu",
            catboost_task_type="CPU",
            xgboost_cuda=False,
            catboost_gpu=False,
            reason="GPU acceleration is disabled",
        )

    xgboost_cuda = False
    catboost_gpu = False
    problems: list[str] = []
    try:
        import xgboost

        xgboost_cuda = bool(xgboost.build_info().get("USE_CUDA", False))
    except Exception as exc:  # noqa: BLE001 - a probe must never fail a run
        problems.append(f"xgboost probe failed ({type(exc).__name__})")
    try:
        import catboost.utils

        catboost_gpu = int(catboost.utils.get_gpu_device_count()) > 0
    except Exception as exc:  # noqa: BLE001
        problems.append(f"catboost probe failed ({type(exc).__name__})")

    if xgboost_cuda or catboost_gpu:
        libraries = [
            name
            for name, available in (("XGBoost", xgboost_cuda), ("CatBoost", catboost_gpu))
            if available
        ]
        reason = "CUDA available for " + ", ".join(libraries)
    else:
        reason = "no CUDA-capable XGBoost/CatBoost backend was detected; using CPU"
    if problems:
        reason = f"{reason} ({'; '.join(problems)})"

    return DeviceInfo(
        gpu_requested=True,
        xgboost_device="cuda" if xgboost_cuda else "cpu",
        catboost_task_type="GPU" if catboost_gpu else "CPU",
        xgboost_cuda=xgboost_cuda,
        catboost_gpu=catboost_gpu,
        reason=reason,
    )


def build_model(
    family: str,
    problem_type: ProblemType,
    *,
    params: dict[str, Any] | None = None,
    device: DeviceInfo | None = None,
    seed: int = config.SEED,
    class_weight: str | None = None,
    class_counts: dict[int, int] | None = None,
) -> ModelBuild:
    """Instantiate a registered model family for a task type."""
    if problem_type not in ("classification", "regression"):
        raise ValueError(f"unsupported problem type '{problem_type}'")
    spec = registry.get_component("model_family", family)
    device = device or detect_device()
    estimator = spec.build(problem_type=problem_type, params=params or {})
    notes: list[str] = []

    current = estimator.get_params(deep=False)
    if "random_state" in current:
        estimator.set_params(random_state=int(seed))
    # Only the libraries that actually parallelise across cores get n_jobs;
    # scikit-learn deprecated it on LogisticRegression.
    if "n_jobs" in current and family in {"RandomForest", "XGBoost", "CatBoost"}:
        estimator.set_params(n_jobs=int(config.N_JOBS))

    if family == "XGBoost":
        notes.extend(
            _configure_xgboost(estimator, device, class_weight, class_counts, seed)
        )
    elif family == "CatBoost":
        notes.extend(_configure_catboost(estimator, device, class_weight, seed))
    elif class_weight == "balanced" and "class_weight" in current:
        estimator.set_params(class_weight="balanced")
    elif class_weight == "balanced":
        notes.append(f"{family} does not accept class weights; none were applied")

    return ModelBuild(
        estimator=estimator,
        family=family,
        problem_type=problem_type,
        effective_params=_estimator_params(estimator),
        device=device,
        class_weight=class_weight,
        notes=notes,
    )


def imbalance_ratio(y: pd.Series | list[Any] | Any) -> float | None:
    """Largest-to-smallest class count, or None for a non-classification target."""
    values = pd.Series(list(y) if not isinstance(y, pd.Series) else y.to_numpy())
    counts = values.value_counts()
    if len(counts) < 2:
        return None
    return float(counts.max() / counts.min())


def resolve_class_weight(
    y: pd.Series | list[Any] | Any, problem_type: ProblemType
) -> str | None:
    """``"balanced"`` for an imbalanced classification target, else None."""
    if problem_type != "classification":
        return None
    values = pd.Series(list(y) if not isinstance(y, pd.Series) else y.to_numpy())
    counts = values.value_counts()
    if len(counts) < 2:
        return None
    minority_share = float(counts.min() / counts.sum())
    return "balanced" if minority_share < config.IMBALANCE_MINORITY_SHARE else None


def class_counts(y: pd.Series | list[Any] | Any) -> dict[int, int]:
    """Class counts keyed by the encoded label, for ``scale_pos_weight``."""
    values = pd.Series(list(y) if not isinstance(y, pd.Series) else y.to_numpy())
    return {int(label): int(count) for label, count in values.value_counts().items()}


# --- Library-specific configuration ---------------------------------------------


def _configure_xgboost(
    estimator: Any,
    device: DeviceInfo,
    class_weight: str | None,
    counts: dict[int, int] | None,
    seed: int,
) -> list[str]:
    notes: list[str] = []
    if not _set_param(estimator, "device", device.xgboost_device):
        notes.append("installed XGBoost has no 'device' parameter; using CPU")
    _set_param(estimator, "tree_method", "hist")
    _set_param(estimator, "verbosity", 0)
    _set_param(estimator, "random_state", int(seed))
    _set_param(estimator, "n_jobs", int(config.N_JOBS))
    if class_weight == "balanced" and counts and len(counts) == 2:
        negative = counts.get(0, 0)
        positive = counts.get(1, 0)
        if positive > 0:
            estimator.set_params(scale_pos_weight=float(negative / positive))
    return notes


def _configure_catboost(
    estimator: Any, device: DeviceInfo, class_weight: str | None, seed: int
) -> list[str]:
    notes: list[str] = []
    # CatBoost's own get_params() hides parameters that are still None, so the
    # constructor signature is the reliable check.
    _set_param(estimator, "random_seed", int(seed))
    _set_param(estimator, "thread_count", int(config.N_JOBS))
    _set_param(estimator, "allow_writing_files", False)
    _set_param(estimator, "verbose", False)
    if _set_param(estimator, "task_type", device.catboost_task_type) and (
        device.catboost_task_type == "GPU"
    ):
        _set_param(estimator, "devices", str(config.GPU_DEVICE_ID))
    if class_weight == "balanced" and not _set_param(
        estimator, "auto_class_weights", "Balanced"
    ):
        notes.append(
            "installed CatBoost has no class-weight parameter; none were applied"
        )
    return notes


def _supports_param(estimator: Any, name: str) -> bool:
    """Whether the estimator accepts ``name``, from get_params or its signature.

    CatBoost's get_params() hides parameters still set to None, while XGBoost
    accepts ``device`` through ``**kwargs`` rather than a named argument, so
    either source can be right.
    """
    try:
        if name in estimator.get_params(deep=False):
            return True
    except Exception:  # noqa: BLE001 - fall through to the signature check
        pass
    try:
        return name in inspect.signature(type(estimator).__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic estimators
        return False


def _set_param(estimator: Any, name: str, value: Any) -> bool:
    if not _supports_param(estimator, name):
        return False
    estimator.set_params(**{name: value})
    return True


def _estimator_params(estimator: Any) -> dict[str, Any]:
    try:
        values = estimator.get_params(deep=False)
    except Exception:  # pragma: no cover - sklearn-compatible estimators always have these
        return {}
    return {
        key: value
        for key, value in values.items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }


def _reject_unknown_params(family: str, params: dict[str, Any]) -> None:  # pragma: no cover
    problems = registry.validate_component_params("model_family", family, params)
    if problems:
        raise InvalidPlanError(
            f"invalid parameters for '{family}': " + "; ".join(problems)
        )
