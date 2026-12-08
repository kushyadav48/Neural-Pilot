"""Fitting models, and retrying a failed GPU fit on CPU.

Training never swallows an error: a failure is raised as ``TrainingError`` with
the family, parameters and device in its details. The one deliberate retry is a
GPU fit that fails — usually a missing driver or an unsupported CatBoost option —
which is retrained from scratch on CPU and reported as a fallback in the
execution diagnostics.

``train_baseline`` fits registry defaults; ``train_tuned`` fits the parameters a
search picked. Both return the fitted pipeline together with what happened while
fitting it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..errors import TrainingError

__all__ = [
    "FitOutcome",
    "fit_pipeline",
    "measure_peak_rss_mb",
    "train_baseline",
    "train_tuned",
]


@dataclass(frozen=True)
class FitOutcome:
    """A fitted pipeline and the facts around fitting it."""

    pipeline: Any
    duration_s: float
    device: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    gpu_fallback: bool = False

    @property
    def describe(self) -> dict[str, Any]:
        return {
            "duration_s": self.duration_s,
            "gpu_fallback": self.gpu_fallback,
            "device": dict(self.device),
            "notes": list(self.notes),
        }


def fit_pipeline(
    pipeline: Any,
    features,
    target,
    *,
    device: dict[str, Any] | None = None,
    cpu_rebuilder: Callable[[], Any] | None = None,
    context: dict[str, Any] | None = None,
) -> FitOutcome:
    """Fit ``pipeline``; retry once on CPU if a GPU fit fails."""
    started = time.perf_counter()
    try:
        pipeline.fit(features, target)
    except Exception as exc:
        gpu_requested = bool((device or {}).get("gpu_requested"))
        if gpu_requested and cpu_rebuilder is not None:
            note = (
                f"GPU fit failed ({type(exc).__name__}: {exc}); the model was "
                "retrained on CPU"
            )
            rebuilt = cpu_rebuilder()
            try:
                rebuilt.fit(features, target)
            except Exception as cpu_exc:
                raise TrainingError(
                    f"model fitting failed on GPU and then on CPU: {cpu_exc}",
                    details={
                        **(context or {}),
                        "gpu_error": f"{type(exc).__name__}: {exc}",
                        "cpu_error": f"{type(cpu_exc).__name__}: {cpu_exc}",
                    },
                ) from cpu_exc
            return FitOutcome(
                pipeline=rebuilt,
                duration_s=time.perf_counter() - started,
                device={
                    **(device or {}),
                    "xgboost_device": "cpu",
                    "catboost_task_type": "CPU",
                    "fallback": True,
                    "reason": note,
                },
                notes=[note],
                gpu_fallback=True,
            )
        raise TrainingError(
            f"model fitting failed: {type(exc).__name__}: {exc}",
            details={
                **(context or {}),
                "error_type": type(exc).__name__,
            },
        ) from exc
    return FitOutcome(
        pipeline=pipeline,
        duration_s=time.perf_counter() - started,
        device=dict(device or {}),
        notes=[],
        gpu_fallback=False,
    )


def train_baseline(
    build_pipeline: Callable[[], Any],
    features,
    target,
    *,
    device: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> FitOutcome:
    """Fit a pipeline built from registry defaults (no tuned parameters)."""
    pipeline = build_pipeline()
    return fit_pipeline(pipeline, features, target, device=device, context=context)


def train_tuned(
    build_pipeline: Callable[[dict[str, Any]], Any],
    params: dict[str, Any],
    features,
    target,
    *,
    device: dict[str, Any] | None = None,
    cpu_rebuilder: Callable[[], Any] | None = None,
    context: dict[str, Any] | None = None,
) -> FitOutcome:
    """Fit a pipeline built from the parameters a search chose."""
    pipeline = build_pipeline(params)
    return fit_pipeline(
        pipeline,
        features,
        target,
        device=device,
        cpu_rebuilder=cpu_rebuilder,
        context=context,
    )


def measure_peak_rss_mb() -> float | None:
    """Process peak resident memory when the platform exposes it."""
    try:
        import resource  # POSIX only; typeshed hides it on Windows.

        # ``resource`` is typed by typeshed for POSIX only, so the members are
        # invisible to a platform-agnostic type check.
        getrusage = getattr(resource, "getrusage")  # noqa: B009
        usage = getrusage(getattr(resource, "RUSAGE_SELF"))  # noqa: B009
        # Linux reports KiB, macOS reports bytes.
        divisor = 1024 * 1024 if usage.ru_maxrss > 10_000_000 else 1024
        return float(usage.ru_maxrss / divisor)
    except Exception:  # noqa: BLE001 - Windows has no resource module
        pass
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process().memory_info().peak_wset / (1024 * 1024))
    except Exception:  # noqa: BLE001
        return None
