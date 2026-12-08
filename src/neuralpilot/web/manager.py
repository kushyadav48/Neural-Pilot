"""Background run execution for the web application.

Each run is one LangGraph thread in the checkpoint store. The manager owns the
worker thread that drives it, the `RunContext` that carries cancellation, and a
small JSON record per run under ``runs/web/`` so the rail can list runs that are
still active (or failed before they reached the experiment store) and so a
finished run keeps its wall-clock duration across a restart.

Reads never go through a worker's compiled graph: they use a separate
read-only orchestrator on its own SQLite connection, with a short retry while a
worker commits. That keeps polling from racing a checkpoint write.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .. import config
from ..graph.context import RunContext
from ..orchestrator import Orchestrator

__all__ = ["ActiveRun", "RunManager", "RunNotFoundError", "RunStateError"]

logger = logging.getLogger(__name__)

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")

ContextFactory = Callable[[], RunContext]
OrchestratorFactory = Callable[[RunContext], Any]


class RunNotFoundError(LookupError):
    """The run id is unknown to the checkpoint store."""


class RunStateError(ValueError):
    """The run is not in a state that accepts this action."""


@dataclass
class ActiveRun:
    """A run this process created or adopted, with its live worker state."""

    run_id: str
    dataset_id: str | None
    dataset_path: str
    dataset_name: str
    goal: str
    budget_s: float
    max_iterations: int
    created_at: str
    context: RunContext
    orchestrator: Any
    thread: threading.Thread | None = None
    finished_at: str | None = None
    error: str | None = None
    last_state: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class RunManager:
    """Create runs, drive them in background threads, and read their state."""

    def __init__(
        self,
        *,
        context_factory: ContextFactory | None = None,
        orchestrator_factory: OrchestratorFactory | None = None,
        meta_dir: str | Path | None = None,
    ) -> None:
        self._context_factory = context_factory or (
            lambda: RunContext(explain=bool(config.SHAP_ENABLED))
        )
        self._orchestrator_factory = orchestrator_factory or (
            lambda context: Orchestrator(context=context)
        )
        self._meta_dir = (
            Path(meta_dir) if meta_dir is not None else Path(config.RUNS_DIR) / "web"
        )
        self._runs: dict[str, ActiveRun] = {}
        self._lock = threading.RLock()
        self._inspector: Any | None = None
        self._inspector_lock = threading.Lock()
        # Request threads poll concurrently; one SQLite connection is shared by
        # the inspector, so reads are serialised.
        self._read_lock = threading.Lock()

    # --- Creation -------------------------------------------------------------

    def start(
        self,
        *,
        dataset_path: str | Path,
        dataset_name: str,
        goal: str,
        budget_s: float,
        max_iterations: int,
        dataset_id: str | None = None,
    ) -> str:
        """Create a run, start its worker and return the new run id."""
        context = self._context_factory()
        orchestrator = self._orchestrator_factory(context)
        state = orchestrator.create_run(
            dataset_path,
            goal,
            name=dataset_name,
            budget_s=float(budget_s),
            max_iterations=int(max_iterations),
        )
        run_id = str(state["run_id"])
        entry = ActiveRun(
            run_id=run_id,
            dataset_id=dataset_id,
            dataset_path=str(dataset_path),
            dataset_name=dataset_name,
            goal=goal,
            budget_s=float(budget_s),
            max_iterations=int(max_iterations),
            created_at=_utc_now(),
            context=context,
            orchestrator=orchestrator,
            last_state=dict(state),
        )
        with self._lock:
            self._runs[run_id] = entry
        self._write_meta(entry, status="running")
        self._spawn(entry, lambda: self._drive(entry))
        logger.info("web run %s started in the background", run_id)
        return run_id

    # --- Actions --------------------------------------------------------------

    def clarify(self, run_id: str, answer: str) -> dict[str, Any]:
        """Resume a paused run with the user's answer, in the background."""
        state = self.state(run_id)
        if state is None:
            raise RunNotFoundError(f"run '{run_id}' does not exist")
        if state.get("status") != "awaiting_clarification":
            raise RunStateError(f"run '{run_id}' is not waiting for clarification")

        entry = self._runs.get(run_id)
        if entry is not None and entry.thread is not None and entry.thread.is_alive():
            raise RunStateError("the run is still processing; try again in a moment")
        if entry is None:
            context = self._context_factory()
            entry = ActiveRun(
                run_id=run_id,
                dataset_id=(self.meta(run_id) or {}).get("dataset_id"),
                dataset_path=str(state.get("dataset_path") or ""),
                dataset_name=str(state.get("dataset_name") or ""),
                goal=str(state.get("user_goal") or ""),
                budget_s=float(state.get("budget_s") or config.RUN_BUDGET_S),
                max_iterations=int(state.get("max_iterations") or config.MAX_ITERATIONS),
                created_at=str((self.meta(run_id) or {}).get("created_at") or _utc_now()),
                context=context,
                orchestrator=self._orchestrator_factory(context),
            )
            with self._lock:
                self._runs[run_id] = entry
        entry.error = None
        entry.finished_at = None
        entry.context.clear_cancelled(run_id)
        self._write_meta(entry, status="running")
        self._spawn(entry, lambda: self._resume(entry, answer))
        return dict(state)

    def cancel(self, run_id: str) -> dict[str, Any]:
        """Ask a run to stop at its next check and keep its best attempt."""
        state = self.state(run_id)
        if state is None:
            raise RunNotFoundError(f"run '{run_id}' does not exist")
        if state.get("status") in ("finalized", "failed"):
            return dict(state)

        entry = self._runs.get(run_id)
        if entry is not None:
            entry.context.mark_cancelled(run_id)
            if state.get("status") == "awaiting_clarification":
                self._write_meta(entry, status="running")
                self._spawn(entry, lambda: self._resume(entry, None, cancel=True))
            else:
                try:
                    entry.orchestrator.cancel(run_id)
                except Exception as exc:  # noqa: BLE001 - the event still applies
                    logger.warning("could not persist cancellation of %s: %s", run_id, exc)
            return self.state(run_id) or dict(state)

        orchestrator = self._orchestrator_factory(self._context_factory())
        try:
            return dict(orchestrator.cancel(run_id))
        finally:
            _close(orchestrator)

    def retry(self, run_id: str) -> str:
        """Start a new run with the same dataset and objective."""
        state = self.state(run_id)
        if state is None:
            raise RunNotFoundError(f"run '{run_id}' does not exist")
        meta = self.meta(run_id) or {}
        return self.start(
            dataset_path=str(state.get("dataset_path") or ""),
            dataset_name=str(state.get("dataset_name") or ""),
            goal=str(state.get("user_goal") or ""),
            budget_s=float(state.get("budget_s") or config.RUN_BUDGET_S),
            max_iterations=int(state.get("max_iterations") or config.MAX_ITERATIONS),
            dataset_id=meta.get("dataset_id"),
        )

    # --- Reads ----------------------------------------------------------------

    def state(self, run_id: str) -> dict[str, Any] | None:
        """The checkpointed state of a run, or None when it does not exist."""
        key = str(run_id or "")
        if not RUN_ID_PATTERN.match(key):
            return None
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                with self._read_lock:
                    return self._read_orchestrator().get_state(key)
            except ValueError:
                return None
            except Exception as exc:  # noqa: BLE001 - a concurrent write; retry briefly
                last_error = exc
                if attempt < 3:
                    time.sleep(0.03 * (attempt + 1))
        entry = self._runs.get(key)
        if entry is not None and entry.last_state is not None:
            return dict(entry.last_state)
        logger.warning("could not read run %s: %s", key, last_error)
        return None

    def meta(self, run_id: str) -> dict[str, Any] | None:
        """The web-layer record for a run (status, timestamps, summary)."""
        key = str(run_id or "")
        if not RUN_ID_PATTERN.match(key):
            return None
        try:
            return json.loads((self._meta_dir / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entry = self._runs.get(key)
            return _entry_meta(entry) if entry is not None else None

    def list_runs(self, *, limit: int = 40) -> list[dict[str, Any]]:
        """Run summaries for the rail, newest first."""
        records: list[dict[str, Any]] = []
        paths: list[Path]
        try:
            paths = list(self._meta_dir.glob("*.json"))
        except OSError:
            paths = []
        for path in paths:
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        records.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return [_list_item(record) for record in records[: max(1, int(limit))]]

    def wait(self, run_id: str, timeout: float | None = None) -> dict[str, Any] | None:
        """Wait for this process's worker of a run (used by tests and shutdown)."""
        entry = self._runs.get(run_id)
        if entry is not None and entry.thread is not None:
            entry.thread.join(timeout)
        return self.state(run_id)

    def close(self) -> None:
        """Close the read-only orchestrator; worker threads end with the process."""
        with self._inspector_lock:
            if self._inspector is not None:
                _close(self._inspector)
                self._inspector = None

    # --- Workers --------------------------------------------------------------

    def _drive(self, entry: ActiveRun) -> None:
        entry.last_state = entry.orchestrator.run_to_completion(entry.run_id)

    def _resume(
        self, entry: ActiveRun, answer: str | None, *, cancel: bool = False
    ) -> None:
        if cancel:
            entry.context.mark_cancelled(entry.run_id)
            entry.last_state = entry.orchestrator.cancel(entry.run_id)
        else:
            entry.last_state = entry.orchestrator.apply_clarification(
                entry.run_id, str(answer or "")
            )

    def _spawn(self, entry: ActiveRun, action: Callable[[], None]) -> None:
        def worker() -> None:
            status = "running"
            try:
                action()
            except Exception as exc:  # noqa: BLE001 - surfaced through the run record
                entry.error = f"{type(exc).__name__}: {exc}"
                logger.exception("run %s stopped unexpectedly", entry.run_id)
            finally:
                state = entry.last_state or {}
                status = str(state.get("status") or "running")
                if entry.error and status not in ("finalized", "failed"):
                    status = "failed"
                if status in ("finalized", "failed"):
                    entry.finished_at = _utc_now()
                    # Finished runs are read through the inspector; release the
                    # worker's checkpoint connection instead of keeping it open.
                    _close(entry.orchestrator)
                self._write_meta(entry, status=status)

        entry.thread = threading.Thread(
            target=worker, name=f"neuralpilot-{entry.run_id}", daemon=True
        )
        entry.thread.start()

    # --- Meta records ---------------------------------------------------------

    def _write_meta(self, entry: ActiveRun, *, status: str) -> None:
        record = _entry_meta(entry)
        record["status"] = status
        if status in ("finalized", "failed"):
            record["finished_at"] = entry.finished_at or _utc_now()
        try:
            self._meta_dir.mkdir(parents=True, exist_ok=True)
            path = self._meta_dir / f"{entry.run_id}.json"
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
            )
            os.replace(temporary, path)
        except OSError as exc:  # a metadata write must never stop a run
            logger.warning("could not record run metadata for %s: %s", entry.run_id, exc)

    def _read_orchestrator(self) -> Any:
        with self._inspector_lock:
            if self._inspector is None:
                self._inspector = self._orchestrator_factory(self._context_factory())
            return self._inspector


# --- Helpers -------------------------------------------------------------------


def _entry_meta(entry: ActiveRun | None) -> dict[str, Any]:
    if entry is None:
        return {}
    state = entry.last_state or {}
    best = state.get("best")
    plan = _field(best, "plan")
    summary = _field(best, "summary")
    validation = _field(best, "validation")
    return {
        "run_id": entry.run_id,
        "dataset_id": entry.dataset_id,
        "dataset_name": entry.dataset_name,
        "goal": entry.goal,
        "status": str(state.get("status") or "running"),
        "created_at": entry.created_at,
        "finished_at": entry.finished_at,
        "budget_s": entry.budget_s,
        "max_iterations": entry.max_iterations,
        "iteration": int(state.get("iteration") or 0),
        "model_family": _field(plan, "model_family"),
        "composite_score": _field(validation, "composite_score"),
        "primary_metric": _field(summary, "primary_metric"),
        "error": entry.error or state.get("error"),
    }


def _field(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _list_item(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": record.get("run_id"),
        "dataset_name": record.get("dataset_name") or "dataset",
        "goal": record.get("goal") or "",
        "status": record.get("status") or "unknown",
        "created_at": record.get("created_at"),
        "finished_at": record.get("finished_at"),
        "iteration": record.get("iteration") or 0,
        "max_iterations": record.get("max_iterations"),
        "model_family": record.get("model_family"),
        "composite_score": record.get("composite_score"),
        "primary_metric": record.get("primary_metric"),
        "error": record.get("error"),
    }


def _close(orchestrator: Any) -> None:
    close = getattr(orchestrator, "close", None)
    if close is not None:
        with contextlib.suppress(Exception):  # closing is best effort
            close()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
