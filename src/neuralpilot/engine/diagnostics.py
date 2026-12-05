"""Execution diagnostics: the complete, JSON-safe record of one attempt.

Every stage of an attempt is timed and its measured facts recorded. Nothing is
dropped when an attempt fails: the recorder keeps the stages that ran, the exact
error (type and message), the seed, the selected components, the device and the
library versions. ``ExecutionDiagnostics`` is what the runner returns on success
and attaches to a raised error's ``details`` on failure.

``to_block_diagnostics`` converts the same record to the ``BlockDiagnostics``
shape the rest of the application already uses.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from .. import config
from ..provenance import lib_versions
from ..schemas import BlockDiagnostics

__all__ = ["DiagnosticRecorder", "ExecutionDiagnostics", "StageRecord"]


class StageRecord(BaseModel):
    """One timed stage, with its measured facts or its error."""

    name: str
    duration_seconds: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ExecutionDiagnostics(BaseModel):
    """Everything worth knowing about how an attempt ran."""

    run_id: str
    status: str = "running"
    started_at: str
    finished_at: str | None = None
    duration_seconds: float = 0.0
    seed: int = config.SEED
    stages: list[StageRecord] = Field(default_factory=list)
    components: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)
    model_family: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    fallbacks: list[dict[str, Any]] = Field(default_factory=list)
    device: dict[str, Any] = Field(default_factory=dict)
    libraries: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    def to_block_diagnostics(self) -> list[BlockDiagnostics]:
        return [
            BlockDiagnostics(
                block=stage.name,
                duration_seconds=float(stage.duration_seconds),
                details=dict(stage.details),
                error=stage.error,
            )
            for stage in self.stages
        ]


class DiagnosticRecorder:
    """Collects stages, fallbacks and errors for one attempt."""

    def __init__(self, run_id: str, *, seed: int = config.SEED) -> None:
        self.run_id = str(run_id)
        self.seed = int(seed)
        self._started_monotonic = time.perf_counter()
        self.started_at = _utc_now()
        self.stages: list[StageRecord] = []
        self.components: dict[str, Any] = {}
        self.training: dict[str, Any] = {}
        self.model_family: str | None = None
        self.metrics: dict[str, float] = {}
        self.errors: list[dict[str, Any]] = []
        self.fallbacks: list[dict[str, Any]] = []
        self.device: dict[str, Any] = {}
        self.notes: list[str] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[StageRecord]:
        """Time one stage; an exception is recorded and re-raised unchanged."""
        record = StageRecord(name=name)
        started = time.perf_counter()
        try:
            yield record
        except Exception as exc:
            record.duration_seconds = time.perf_counter() - started
            record.error = f"{type(exc).__name__}: {exc}"
            self.stages.append(record)
            self.errors.append(
                {
                    "stage": name,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            raise
        record.duration_seconds = time.perf_counter() - started
        self.stages.append(record)

    def note(self, message: str) -> None:
        self.notes.append(str(message))

    def fallback(self, record: dict[str, Any]) -> None:
        self.fallbacks.append(dict(record))

    def configure(
        self,
        *,
        components: dict[str, Any] | None = None,
        model_family: str | None = None,
        device: dict[str, Any] | None = None,
        training: dict[str, Any] | None = None,
    ) -> None:
        if components is not None:
            self.components.update(components)
        if model_family is not None:
            self.model_family = str(model_family)
        if device is not None:
            self.device = dict(device)
        if training is not None:
            self.training.update(training)

    def finish(
        self, *, status: str = "succeeded", metrics: dict[str, float] | None = None
    ) -> ExecutionDiagnostics:
        if metrics is not None:
            self.metrics = {str(name): float(value) for name, value in metrics.items()}
        return ExecutionDiagnostics(
            run_id=self.run_id,
            status=status,
            started_at=self.started_at,
            finished_at=_utc_now(),
            duration_seconds=float(time.perf_counter() - self._started_monotonic),
            seed=self.seed,
            stages=list(self.stages),
            components=dict(self.components),
            training=dict(self.training),
            model_family=self.model_family,
            metrics=dict(self.metrics),
            errors=list(self.errors),
            fallbacks=list(self.fallbacks),
            device=dict(self.device),
            libraries=lib_versions(),
            notes=list(self.notes),
        )

    def fail(self, error: BaseException) -> ExecutionDiagnostics:
        """Finalise a failed attempt, keeping the error in the record."""
        message = f"{type(error).__name__}: {error}"
        if not any(
            entry.get("message") == str(error) and entry.get("type") == type(error).__name__
            for entry in self.errors
        ):
            self.errors.append(
                {"stage": "execution", "type": type(error).__name__, "message": str(error)}
            )
            self.notes.append(f"attempt failed: {message}")
        return self.finish(status="failed")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
