"""SQLite experiment log: one row per run and one row per iteration.

A stored run keeps everything later planning reads without re-running anything:
its dataset meta-features, the pipeline plan, the model configuration, the
evaluation results and composite scores, the weakest block per iteration, the
final decision and the saved model path. ``ExperimentRecord`` is the row and
``ExperimentRepository`` is the store at ``runs/experiments.sqlite3``.

The schema is created and migrated by ``memory.migrations`` on first use, and
the same ``run_id`` saved twice updates its row instead of duplicating it
(iterations are kept). JSON is written with sorted keys so two equal records
produce identical bytes. SQLite failures raise ``RepositoryError``; an empty
store returns empty results rather than failing.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from .. import config
from ..errors import RepositoryError
from ..schemas import AttemptSummary, Decision, IterationLog
from .migrations import apply_migrations

__all__ = ["ExperimentRecord", "ExperimentRepository"]

_RUN_COLUMNS = (
    "run_id",
    "created_at",
    "dataset_name",
    "dataset_fingerprint",
    "n_rows",
    "n_cols",
    "n_classes",
    "missing_pct",
    "categorical_ratio",
    "meta_features",
    "plan",
    "model_family",
    "model_config",
    "metrics",
    "cv_metrics",
    "composite_score",
    "accuracy_norm",
    "latency_norm",
    "interp_norm",
    "primary_metric",
    "latency_ms_per_1k",
    "weakest_block",
    "final_decision",
    "decision_rationale",
    "feasible",
    "constraint_results",
    "model_path",
)

_ITERATION_COLUMNS = (
    "run_id",
    "iteration",
    "created_at",
    "signature",
    "plan_source",
    "plan_summary",
    "composite_score",
    "accuracy_norm",
    "latency_norm",
    "interp_norm",
    "primary_metric",
    "cv_mean",
    "cv_std",
    "latency_ms_per_1k",
    "weakest_block",
    "decision",
    "decision_rationale",
    "decision_forced",
    "candidates",
    "plan_adjustments",
    "fallbacks",
    "verification_warnings",
)


@dataclass(frozen=True)
class ExperimentRecord:
    """One finished run, as the experiment store keeps it.

    The five retrieval meta-features are read from ``meta_features`` through
    the properties, so they cannot drift from the stored metadata.
    """

    run_id: str
    dataset_name: str
    meta_features: dict[str, Any]
    created_at: str = field(default_factory=lambda: _utc_now())
    dataset_fingerprint: str | None = None
    plan: dict[str, Any] = field(default_factory=dict)
    model_family: str | None = None
    model_config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    cv_metrics: dict[str, Any] = field(default_factory=dict)
    composite_score: float | None = None
    accuracy_norm: float | None = None
    latency_norm: float | None = None
    interp_norm: float | None = None
    primary_metric: str | None = None
    latency_ms_per_1k: float | None = None
    weakest_block: str | None = None
    final_decision: str | None = None
    decision_rationale: str | None = None
    feasible: bool | None = None
    constraint_results: list[dict[str, Any]] = field(default_factory=list)
    model_path: str | None = None

    def _number(self, key: str) -> float:
        try:
            return float(self.meta_features.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @property
    def n_rows(self) -> int:
        return int(self._number("n_rows"))

    @property
    def n_cols(self) -> int:
        return int(self._number("n_cols"))

    @property
    def n_classes(self) -> int:
        return int(self._number("n_classes"))

    @property
    def missing_pct(self) -> float:
        return self._number("missing_pct")

    @property
    def categorical_ratio(self) -> float:
        return self._number("categorical_ratio")

    def vector(self) -> list[float]:
        """Raw retrieval vector ``[n_rows, n_cols, n_classes, missing_pct,
        categorical_ratio]``; ``memory.similarity`` scales it before use."""
        return [
            float(self.n_rows),
            float(self.n_cols),
            float(self.n_classes),
            self.missing_pct,
            self.categorical_ratio,
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "dataset_name": self.dataset_name,
            "dataset_fingerprint": self.dataset_fingerprint,
            "meta_features": dict(self.meta_features),
            "plan": dict(self.plan),
            "model_family": self.model_family,
            "model_config": dict(self.model_config),
            "metrics": dict(self.metrics),
            "cv_metrics": dict(self.cv_metrics),
            "composite_score": self.composite_score,
            "accuracy_norm": self.accuracy_norm,
            "latency_norm": self.latency_norm,
            "interp_norm": self.interp_norm,
            "primary_metric": self.primary_metric,
            "latency_ms_per_1k": self.latency_ms_per_1k,
            "weakest_block": self.weakest_block,
            "final_decision": self.final_decision,
            "decision_rationale": self.decision_rationale,
            "feasible": self.feasible,
            "constraint_results": list(self.constraint_results),
            "model_path": self.model_path,
        }


class ExperimentRepository:
    """The experiment log; each call opens, migrates if needed, then closes."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else Path(config.DB_PATH)
        self._initialized = False

    def initialize(self) -> int:
        """Create or migrate the schema and return its version."""
        with self._connection() as connection:
            try:
                return int(apply_migrations(connection))
            except sqlite3.Error as exc:
                raise RepositoryError(
                    f"the experiment store could not be migrated: {exc}",
                    details={"path": str(self.path)},
                ) from exc

    def save(self, record: ExperimentRecord) -> None:
        """Insert or update ``record``'s run row (iterations are kept)."""
        assignments = ", ".join(
            f"{name} = excluded.{name}" for name in _RUN_COLUMNS if name != "run_id"
        )
        sql = (
            f"INSERT INTO runs ({', '.join(_RUN_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _RUN_COLUMNS)}) "
            f"ON CONFLICT(run_id) DO UPDATE SET {assignments}"
        )
        self._write(sql, _run_values(record))

    def record_iteration(self, run_id: str, log: IterationLog) -> None:
        """Insert or update one iteration of ``run_id`` (execution history)."""
        assignments = ", ".join(
            f"{name} = excluded.{name}"
            for name in _ITERATION_COLUMNS
            if name not in ("run_id", "iteration")
        )
        sql = (
            f"INSERT INTO iterations ({', '.join(_ITERATION_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _ITERATION_COLUMNS)}) "
            f"ON CONFLICT(run_id, iteration) DO UPDATE SET {assignments}"
        )
        self._write(sql, _iteration_values(run_id, log))

    def get(self, run_id: str) -> ExperimentRecord | None:
        """The stored run, or None when it is not in the store."""
        with self._connection() as connection:
            row = self._read_one(
                connection, "SELECT * FROM runs WHERE run_id = ?", (str(run_id),)
            )
        return None if row is None else _record(row)

    def records(self, *, limit: int | None = None) -> Sequence[ExperimentRecord]:
        """Stored runs, newest first; ``limit`` caps the rows read."""
        sql = "SELECT * FROM runs ORDER BY created_at DESC, run_id"
        parameters: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            parameters = (max(int(limit), 0),)
        with self._connection() as connection:
            rows = self._read_all(connection, sql, parameters)
        return [_record(row) for row in rows]

    def iterations(self, run_id: str) -> list[IterationLog]:
        """One run's execution history, in iteration order."""
        with self._connection() as connection:
            rows = self._read_all(
                connection,
                "SELECT * FROM iterations WHERE run_id = ? ORDER BY iteration",
                (str(run_id),),
            )
        return [_iteration_log(row) for row in rows]

    def attempts(self, run_id: str) -> list[AttemptSummary]:
        """The run's measured attempts, for the Pareto front and warm starts."""
        record = self.get(run_id)
        plan = dict(record.plan) if record is not None else {}
        tuning = plan.get("tuning")
        feature_steps = plan.get("feature_engineering") or []
        return [
            AttemptSummary(
                signature=log.signature,
                iteration=log.iteration,
                model_family=(record.model_family if record is not None else None) or "",
                preprocessing=[
                    str(step.get("component", ""))
                    for step in plan.get("preprocessing") or []
                    if isinstance(step, dict)
                ],
                feature_engineering=[
                    str(step.get("name", ""))
                    for step in feature_steps
                    if isinstance(step, dict)
                ],
                tuning=str(tuning.get("component", ""))
                if isinstance(tuning, dict)
                else "",
                best_params=dict(record.model_config) if record is not None else {},
                primary_metric=log.primary_metric,
                cv_mean=log.cv_mean,
                cv_std=log.cv_std,
                composite_score=log.composite_score,
                latency_ms_per_1k=log.latency_ms_per_1k,
                interp_norm=log.interp_norm,
            )
            for log in self.iterations(run_id)
        ]

    # --- Connections ---------------------------------------------------------

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path)
        except (OSError, sqlite3.Error) as exc:
            raise RepositoryError(
                f"the experiment store could not be opened: {exc}",
                details={"path": str(self.path)},
            ) from exc
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            if not self._initialized:
                apply_migrations(connection)
                self._initialized = True
            yield connection
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"the experiment store failed: {exc}", details={"path": str(self.path)}
            ) from exc
        finally:
            connection.close()

    def _write(self, sql: str, values: tuple[Any, ...]) -> None:
        with self._connection() as connection, connection:
            connection.execute(sql, values)

    def _read_one(
        self, connection: sqlite3.Connection, sql: str, parameters: tuple[Any, ...]
    ) -> sqlite3.Row | None:
        return connection.execute(sql, parameters).fetchone()

    def _read_all(
        self, connection: sqlite3.Connection, sql: str, parameters: tuple[Any, ...]
    ) -> list[sqlite3.Row]:
        return list(connection.execute(sql, parameters).fetchall())


# --- Row conversion --------------------------------------------------------------


def _run_values(record: ExperimentRecord) -> tuple[Any, ...]:
    return (
        record.run_id,
        record.created_at,
        record.dataset_name,
        record.dataset_fingerprint,
        record.n_rows,
        record.n_cols,
        record.n_classes,
        record.missing_pct,
        record.categorical_ratio,
        _encode(record.meta_features),
        _encode(record.plan),
        record.model_family,
        _encode(record.model_config),
        _encode(record.metrics),
        _encode(record.cv_metrics),
        record.composite_score,
        record.accuracy_norm,
        record.latency_norm,
        record.interp_norm,
        record.primary_metric,
        record.latency_ms_per_1k,
        record.weakest_block,
        record.final_decision,
        record.decision_rationale,
        None if record.feasible is None else int(record.feasible),
        _encode([_plain(item) for item in record.constraint_results]),
        record.model_path,
    )


def _iteration_values(run_id: str, log: IterationLog) -> tuple[Any, ...]:
    return (
        str(run_id),
        int(log.iteration),
        _utc_now(),
        log.signature,
        log.plan_source,
        _encode(log.plan_summary),
        float(log.composite_score),
        float(log.accuracy_norm),
        float(log.latency_norm),
        float(log.interp_norm),
        log.primary_metric,
        float(log.cv_mean),
        float(log.cv_std),
        float(log.latency_ms_per_1k),
        log.weakest_block,
        log.decision,
        log.decision_rationale,
        int(log.decision_forced),
        _encode(log.candidates),
        _encode(log.plan_adjustments),
        _encode(log.fallbacks),
        _encode(log.verification_warnings),
    )


def _record(row: sqlite3.Row) -> ExperimentRecord:
    run_id = str(row["run_id"])
    return ExperimentRecord(
        run_id=run_id,
        dataset_name=str(row["dataset_name"]),
        meta_features=dict(_decode(row["meta_features"], run_id, "meta_features")),
        created_at=str(row["created_at"]),
        dataset_fingerprint=row["dataset_fingerprint"],
        plan=dict(_decode(row["plan"], run_id, "plan")),
        model_family=row["model_family"],
        model_config=dict(_decode(row["model_config"], run_id, "model_config")),
        metrics=dict(_decode(row["metrics"], run_id, "metrics")),
        cv_metrics=dict(_decode(row["cv_metrics"], run_id, "cv_metrics")),
        composite_score=row["composite_score"],
        accuracy_norm=row["accuracy_norm"],
        latency_norm=row["latency_norm"],
        interp_norm=row["interp_norm"],
        primary_metric=row["primary_metric"],
        latency_ms_per_1k=row["latency_ms_per_1k"],
        weakest_block=row["weakest_block"],
        final_decision=row["final_decision"],
        decision_rationale=row["decision_rationale"],
        feasible=None if row["feasible"] is None else bool(row["feasible"]),
        constraint_results=list(
            _decode(row["constraint_results"], run_id, "constraint_results")
        ),
        model_path=row["model_path"],
    )


def _iteration_log(row: sqlite3.Row) -> IterationLog:
    run_id = str(row["run_id"])
    iteration = int(row["iteration"])
    return IterationLog(
        iteration=iteration,
        plan_summary=dict(_decode(row["plan_summary"], run_id, "plan_summary")),
        signature=str(row["signature"]),
        plan_source=str(row["plan_source"]),
        composite_score=float(row["composite_score"]),
        accuracy_norm=float(row["accuracy_norm"]),
        latency_norm=float(row["latency_norm"]),
        interp_norm=float(row["interp_norm"]),
        primary_metric=str(row["primary_metric"]),
        cv_mean=float(row["cv_mean"]),
        cv_std=float(row["cv_std"]),
        latency_ms_per_1k=float(row["latency_ms_per_1k"]),
        weakest_block=str(row["weakest_block"]),
        decision=_decision(row["decision"]),
        decision_rationale=str(row["decision_rationale"]),
        decision_forced=bool(row["decision_forced"]),
        candidates=list(_decode(row["candidates"], run_id, f"candidates/{iteration}")),
        plan_adjustments=list(
            _decode(row["plan_adjustments"], run_id, f"plan_adjustments/{iteration}")
        ),
        fallbacks=list(_decode(row["fallbacks"], run_id, f"fallbacks/{iteration}")),
        verification_warnings=list(
            _decode(
                row["verification_warnings"],
                run_id,
                f"verification_warnings/{iteration}",
            )
        ),
    )


def _decision(value: Any) -> Decision:
    text = str(value)
    if text not in ("accept", "refine", "replan", "stop"):  # pragma: no cover - guarded write
        raise RepositoryError(f"stored decision '{text}' is not a valid outcome")
    return cast(Decision, text)


def _plain(item: Any) -> Any:
    return item.model_dump() if hasattr(item, "model_dump") else dict(item)


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _decode(value: Any, run_id: str, column: str) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError) as exc:
        raise RepositoryError(
            f"stored '{column}' for run '{run_id}' is not valid JSON",
            details={"run_id": run_id, "column": column},
        ) from exc


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
