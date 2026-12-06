"""The live objects a graph node needs, kept out of the checkpoint.

`NPState` holds only serialisable data. A `RunContext` holds the seams that
cannot be checkpointed: the LLM caller the agents use, the experiment store, the
optional MLflow tracker, the cached datasets and the execution-engine entry
point. Nodes receive it through their closure (see `graph.build`), so a resumed
run rebuilds the context from the process, never from the checkpoint.

`executor` is the deterministic execution engine (`engine.runner.run_plan`) and
is the only way a node runs a pipeline. A test may inject a stand-in to control
measured outcomes; the graph never executes a plan itself.

Cancellation is a per-run event held here plus the `cancelled` state flag. The
event makes a cancel visible to the node that is about to do the expensive work;
the flag keeps it visible after a restart, because it is checkpointed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import config
from ..engine.runner import ExecutionOutcome, run_plan
from ..llm_langchain import StructuredCaller
from ..memory.store import ExperimentRepository
from ..tracking import ExperimentTracker
from .resources import ResourceStore

__all__ = ["Executor", "RunContext"]

Executor = Callable[..., ExecutionOutcome]


@dataclass
class RunContext:
    """Everything a node needs that must not be written to a checkpoint."""

    llm: StructuredCaller | None = None
    repository: ExperimentRepository | None = None
    tracker: ExperimentTracker | None = None
    resources: ResourceStore = field(default_factory=ResourceStore)
    executor: Executor = run_plan
    # SHAP explanations are optional and slow; a run opts in explicitly.
    explain: bool = False
    models_dir: Path | None = None
    reports_dir: Path | None = None
    _events: dict[str, threading.Event] = field(default_factory=dict, repr=False)
    _default_tracker: ExperimentTracker | None = field(default=None, repr=False)

    # --- Stores ---------------------------------------------------------------

    @property
    def store(self) -> ExperimentRepository:
        """The experiment log, created on first use with ``config.DB_PATH``."""
        if self.repository is None:
            self.repository = ExperimentRepository()
        return self.repository

    def tracker_client(self) -> ExperimentTracker:
        """The MLflow tracker; a disabled tracker is a no-op, never an error."""
        if self.tracker is not None:
            return self.tracker
        if self._default_tracker is None:
            self._default_tracker = ExperimentTracker()
        return self._default_tracker

    @property
    def models(self) -> Path:
        return Path(self.models_dir) if self.models_dir is not None else Path(config.MODELS_DIR)

    @property
    def reports(self) -> Path:
        return Path(self.reports_dir) if self.reports_dir is not None else Path(
            config.REPORTS_DIR
        )

    def tracker_failures(self) -> list[dict[str, str]]:
        """Tracking errors recorded so far. Observability never fails a run."""
        tracker = self.tracker if self.tracker is not None else self._default_tracker
        return list(tracker.failures) if tracker is not None else []

    # --- Cancellation ---------------------------------------------------------

    def mark_cancelled(self, run_id: str) -> None:
        """Signal the run's work to stop at the next check."""
        self._events.setdefault(str(run_id), threading.Event()).set()

    def is_cancelled(self, run_id: str | None) -> bool:
        event = self._events.get(str(run_id)) if run_id else None
        return bool(event is not None and event.is_set())

    def clear_cancelled(self, run_id: str) -> None:
        event = self._events.get(str(run_id))
        if event is not None:
            event.clear()

    def extra(self) -> dict[str, Any]:
        """Diagnostic view for logs; never contains a token or a dataset row."""
        return {
            "llm": "injected" if self.llm is not None else "default",
            "executor": getattr(self.executor, "__name__", type(self.executor).__name__),
            "explain": self.explain,
        }
