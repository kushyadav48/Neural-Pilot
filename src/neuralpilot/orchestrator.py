"""The public orchestration interface: create, run, clarify, cancel.

`Orchestrator` owns one compiled graph (nodes bound to one `RunContext`) and
exposes the three calls the application needs:

    create_run(dataset_path, goal, ...)   -> the run's initial state
    run_to_completion(run_id)             -> state at the end or at a pause
    apply_clarification(run_id, answer)   -> state after resuming

plus `cancel(run_id)`, `get_state(run_id)`, `iterations(run_id)` and
`report(run_id)` for polling.

A run is a LangGraph thread in ``runs/graph.sqlite3``; every state change is
written after each node. That means a run interrupted by a crash, a restart or a
clarification resumes from its last completed node, in any process that opens
the same database: `Orchestrator(context=RunContext(...)).run_to_completion(id)`
picks it up, and `apply_clarification` supplies the answer the pause was waiting
for. Nothing about the workflow is kept only in memory (except the cancellation
event, which the checkpointed `cancelled` flag backs up).

The graph only ever executes a plan through `RunContext.executor`, which
defaults to the deterministic execution engine (`engine.runner.run_plan`).
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.types import Command

from . import config
from .errors import DatasetLoadError
from .graph import nodes, routing
from .graph.build import NODE_NAMES, build_graph
from .graph.context import RunContext
from .graph.state import NPState, plan_reset
from .schemas import IterationLog

__all__ = [
    "Orchestrator",
    "apply_clarification",
    "cancel",
    "create_run",
    "get_orchestrator",
    "run_to_completion",
]

logger = logging.getLogger(__name__)


class Orchestrator:
    """The façade over one compiled orchestration graph."""

    def __init__(
        self,
        *,
        context: RunContext | None = None,
        graph: Any | None = None,
        checkpointer_path: str | Path | None = None,
    ) -> None:
        self.context = context or RunContext()
        self.checkpointer_path = (
            Path(checkpointer_path)
            if checkpointer_path is not None
            else Path(config.GRAPH_DB_PATH)
        )
        self._graph = graph or build_graph(self.context, path=self.checkpointer_path)

    # --- Creation -------------------------------------------------------------

    def create_run(
        self,
        dataset_path: str | Path,
        goal: str = "",
        *,
        name: str | None = None,
        run_id: str | None = None,
        seed: int | None = None,
        budget_s: float | None = None,
        max_iterations: int | None = None,
    ) -> dict[str, Any]:
        """Validate the inputs and write the run's first checkpoint.

        Nothing is measured here: the first node parses the dataset and the
        Requirement Agent runs only when `run_to_completion` starts the graph, so
        creating a run is cheap and can be done before a background worker.
        """
        path = Path(dataset_path).expanduser()
        if not path.is_file():
            raise DatasetLoadError(
                "the uploaded dataset could not be found", details={"path": str(path)}
            )
        resolved_id = str(run_id or _new_run_id())
        if self._snapshot(resolved_id) is not None:
            raise ValueError(f"run '{resolved_id}' already exists")

        initial: NPState = {
            "run_id": resolved_id,
            "dataset_path": str(path.resolve()),
            "dataset_name": name or path.name,
            "user_goal": str(goal or "").strip(),
            "seed": int(seed if seed is not None else config.SEED),
            "budget_s": float(budget_s if budget_s is not None else config.RUN_BUDGET_S),
            "max_iterations": max(1, int(
                max_iterations if max_iterations is not None else config.MAX_ITERATIONS
            )),
            "status": "running",
            "iteration": 0,
            "clarification_rounds": 0,
            "clarification_resolved": None,
            "cancelled": False,
            "candidates": None,
            # A stable shape for the web layer: a run always carries these keys.
            "requirement": None,
            "best": None,
            "decision": None,
            "previous_plan": None,
            "last_reflection": None,
            "replan_requested": False,
            "mlflow_run_id": None,
            "model_path": None,
            "final_report": None,
            "error": None,
            "failed_node": None,
            "data_notes": [],
            "similar_experiments": [],
            "knowledge_passages": [],
            "attempts": [],
            "score_history": [],
            "weakest_block_history": [],
            "iteration_logs": [],
            "unsupported_recommendations": [],
            "seen_signatures": [],
            "verification_failures": [],
            "execution_errors": [],
            "tracking_failures": [],
            "agent_decisions": [],
            **plan_reset(),
        }
        self._graph.update_state(self._config(resolved_id, initial), initial)
        logger.info("created run %s for %s", resolved_id, initial["dataset_name"])
        return dict(initial)

    # --- Execution ------------------------------------------------------------

    def run_to_completion(self, run_id: str) -> dict[str, Any]:
        """Run until the graph ends or pauses for a clarification.

        Calling it on a paused run returns the pause without consuming it; call
        `apply_clarification` to answer. Calling it on a finished run returns
        the final state, so a poller can call it repeatedly.
        """
        snapshot = self._require(run_id)
        if snapshot.values.get("status") == "awaiting_clarification":
            return self._values(snapshot.values)
        if snapshot.next:
            logger.info("resuming run %s from its last checkpoint", run_id)
            return self._invoke(None, run_id, snapshot.values)
        return self._values(snapshot.values)

    def apply_clarification(self, run_id: str, answer: str) -> dict[str, Any]:
        """Resume a paused run with the user's answer to its one question."""
        snapshot = self._require(run_id)
        if snapshot.values.get("status") != "awaiting_clarification":
            raise ValueError(f"run '{run_id}' is not waiting for clarification")
        self.context.clear_cancelled(run_id)
        logger.info("run %s resumed with a clarification", run_id)
        return self._invoke(Command(resume=str(answer)), run_id, snapshot.values)

    def cancel(self, run_id: str) -> dict[str, Any]:
        """Cancel a run: immediate for the next check, durable across a restart.

        A run paused on a clarification is resumed with the cancellation
        sentinel, so the clarification is not left pending forever. A run that
        is mid-iteration stops at the next guardrail and finalizes the best
        attempt it already completed.
        """
        self.context.mark_cancelled(run_id)
        snapshot = self._require(run_id)
        if snapshot.values.get("status") == "awaiting_clarification":
            return self._invoke(Command(resume=nodes.CLARIFY_CANCEL), run_id, snapshot.values)
        if (
            not snapshot.next
            and snapshot.values.get("status") in ("finalized", "failed")
        ):
            return self._values({**snapshot.values, "cancelled": True})
        try:
            self._graph.update_state(
                self._config(run_id, snapshot.values), {"cancelled": True}
            )
        except Exception as exc:  # noqa: BLE001 - the in-memory event still applies
            logger.warning("could not persist the cancellation of %s: %s", run_id, exc)
        return self._values(
            {**self._require(run_id).values, "cancelled": True, "stop_requested": "cancelled"}
        )

    # --- Inspection -----------------------------------------------------------

    def get_state(self, run_id: str) -> dict[str, Any]:
        return self._values(self._require(run_id).values)

    def status(self, run_id: str) -> str:
        return str(self._require(run_id).values.get("status") or "unknown")

    def iterations(self, run_id: str) -> list[IterationLog]:
        return list(self._require(run_id).values.get("iteration_logs") or [])

    def report(self, run_id: str) -> dict[str, Any] | None:
        return self._require(run_id).values.get("final_report")

    def best_attempt(self, run_id: str) -> Any:
        return self._require(run_id).values.get("best")

    @property
    def node_names(self) -> tuple[str, ...]:
        return NODE_NAMES

    def close(self) -> None:
        """Close the checkpointer's SQLite connection."""
        connection = getattr(self._graph.checkpointer, "conn", None)
        if connection is not None:
            connection.close()

    # --- Internals ------------------------------------------------------------

    def _snapshot(self, run_id: str) -> Any:
        try:
            snapshot = self._graph.get_state(self._config(run_id))
        except Exception:  # noqa: BLE001 - a missing thread is "no run"
            return None
        if snapshot is None or snapshot.created_at is None:
            return None
        return snapshot

    def _require(self, run_id: str) -> Any:
        snapshot = self._snapshot(run_id)
        if snapshot is None:
            raise ValueError(f"run '{run_id}' does not exist; call create_run first")
        return snapshot

    def _config(
        self, run_id: str, values: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        provided = (values or {}).get("max_iterations")
        iterations = max(int(provided or config.MAX_ITERATIONS), config.MAX_ITERATIONS)
        return {
            "configurable": {"thread_id": str(run_id)},
            "recursion_limit": routing.recursion_limit(iterations),
        }

    def _invoke(
        self, payload: Any, run_id: str, values: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        result = self._graph.invoke(payload, self._config(run_id, values))
        return self._values(result)

    @staticmethod
    def _values(values: dict[str, Any] | None) -> dict[str, Any]:
        return {
            key: value
            for key, value in dict(values or {}).items()
            if not str(key).startswith("__")
        }


# --- Module-level convenience interface ------------------------------------------

_DEFAULT: Orchestrator | None = None


def get_orchestrator() -> Orchestrator:
    """The process-wide orchestrator (created on first use)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Orchestrator()
    return _DEFAULT


def create_run(
    dataset_path: str | Path, goal: str = "", **options: Any
) -> dict[str, Any]:
    return get_orchestrator().create_run(dataset_path, goal, **options)


def run_to_completion(run_id: str) -> dict[str, Any]:
    return get_orchestrator().run_to_completion(run_id)


def apply_clarification(run_id: str, answer: str) -> dict[str, Any]:
    return get_orchestrator().apply_clarification(run_id, answer)


def cancel(run_id: str) -> dict[str, Any]:
    return get_orchestrator().cancel(run_id)


def _new_run_id() -> str:
    return f"np-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
