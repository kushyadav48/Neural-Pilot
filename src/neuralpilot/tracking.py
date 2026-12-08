"""Optional MLflow tracking: a parent run per run, a child run per candidate.

Tracked on the parent: the run id, the dataset meta-features, the plan and the
model configuration as parameters; the holdout metrics and composite score as
metrics; the saved model and the final report as artifacts.

Tracked on each candidate (a nested run tagged with MLflow's
``mlflow.parentRunId``): its parameters (encoder, scaler, model family,
tuner, effective hyperparameters), its metrics (CV mean/std, composite score,
latency) and its artifacts.

Tracking is observability, never part of a run's result. Every call is
wrapped: mlflow is imported lazily, a failure (missing package, migration
refused, store unreachable, a bad value) is logged and recorded in
``failures`` as ``{"operation", "error"}``, and the run continues.
``config.MLFLOW_ENABLED`` off makes every method a no-op. Parameters, tags
and metric keys are cleaned to the characters MLflow accepts, non-finite
metrics are dropped, and non-primitive parameter values are stored as sorted
JSON so equal values produce identical strings.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import config

__all__ = ["ExperimentTracker"]

logger = logging.getLogger(__name__)

# MLflow's own tag key (``mlflow.utils.mlflow_tags.MLFLOW_PARENT_RUN_ID``).
_PARENT_RUN_TAG = "mlflow.parentRunId"
_ALLOWED_CHARACTERS = re.compile(r"[^A-Za-z0-9_. /-]")


class ExperimentTracker:
    """A guarded MLflow client: every method returns whether it succeeded."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        tracking_uri: str | None = None,
        experiment: str | None = None,
        artifact_root: str | Path | None = None,
    ) -> None:
        self.enabled = config.MLFLOW_ENABLED if enabled is None else bool(enabled)
        self.tracking_uri = tracking_uri or config.MLFLOW_TRACKING_URI
        self.experiment = experiment or config.MLFLOW_EXPERIMENT
        self.artifact_root = artifact_root or config.MLFLOW_ARTIFACT_ROOT
        self.failures: list[dict[str, str]] = []
        self._client: Any | None = None
        self._experiment_id: str | None = None

    def start_run(
        self,
        run_id: str,
        *,
        name: str | None = None,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        artifacts: Sequence[str | Path] = (),
    ) -> str | None:
        """Create the parent run; returns its MLflow id or None."""
        if not self.enabled:
            return None
        try:
            created = self._create(
                name or str(run_id),
                {"neuralpilot.run_id": str(run_id), **dict(tags or {})},
            )
        except Exception as exc:  # noqa: BLE001 - tracking must never fail a run
            self._fail("start_run", exc)
            return None
        self.log_params(created, params or {})
        for path in artifacts:
            self.log_artifact(created, path)
        return created

    def start_candidate(
        self,
        parent_run_id: str | None,
        *,
        name: str,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        artifacts: Sequence[str | Path] = (),
    ) -> str | None:
        """Create a child run of ``parent_run_id`` for one measured candidate."""
        if not self.enabled:
            return None
        values = dict(tags or {})
        if parent_run_id:
            values[_PARENT_RUN_TAG] = str(parent_run_id)
        try:
            created = self._create(str(name), values)
        except Exception as exc:  # noqa: BLE001
            self._fail("start_candidate", exc)
            return None
        self.log_params(created, params or {})
        self.log_metrics(created, metrics or {})
        for path in artifacts:
            self.log_artifact(created, path)
        return created

    def log_params(
        self, run_id: str | None, params: Mapping[str, Any]
    ) -> bool:
        """Log cleaned parameters; returns whether the call succeeded."""
        if not run_id:
            return False
        def log(client: Any) -> None:
            for key, value in _params(params).items():
                client.log_param(str(run_id), key, value)

        return self._guard("log_params", log)

    def log_metrics(
        self,
        run_id: str | None,
        metrics: Mapping[str, Any],
        *,
        step: int | None = None,
    ) -> bool:
        """Log finite numeric metrics at an optional step."""
        if not run_id:
            return False
        values = _metrics(metrics)
        step_number = int(0 if step is None else step)

        def log(client: Any) -> None:
            for key, value in values.items():
                client.log_metric(str(run_id), key, value, step=step_number)

        return self._guard("log_metrics", log)

    def log_artifact(
        self,
        run_id: str | None,
        path: str | Path,
        *,
        artifact_path: str | None = None,
    ) -> bool:
        """Log one local file or directory as an artifact; False on failure."""
        if not run_id:
            return False
        return self._guard(
            "log_artifact",
            lambda client: client.log_artifact(
                str(run_id), str(path), artifact_path=artifact_path
            ),
        )

    def finish(self, run_id: str | None, *, failed: bool = False) -> bool:
        """Terminate a run; ``failed`` marks a failed parent run."""
        if not run_id:
            return False
        status = "FAILED" if failed else "FINISHED"
        return self._guard(
            "finish", lambda client: client.set_terminated(str(run_id), status)
        )

    # --- Internals -----------------------------------------------------------

    def _create(self, name: str, tags: Mapping[str, Any]) -> str:
        client = self._mlflow_client()
        if self._experiment_id is None:  # pragma: no cover - set by the client
            raise RuntimeError("MLflow experiment id is not available")
        run = client.create_run(
            self._experiment_id, run_name=str(name), tags=_tags(tags)
        )
        return str(run.info.run_id)

    def _guard(self, operation: str, function: Any) -> bool:
        if not self.enabled:
            return False
        try:
            client = self._mlflow_client()
            function(client)
            return True
        except Exception as exc:  # noqa: BLE001 - tracking must never fail a run
            self._fail(operation, exc)
            return False

    def _fail(self, operation: str, error: BaseException) -> None:
        logger.warning(
            "MLflow %s failed (tracking never fails a run): %s: %s",
            operation,
            type(error).__name__,
            error,
        )
        self.failures.append(
            {"operation": operation, "error": f"{type(error).__name__}: {error}"}
        )
        return None

    def _mlflow_client(self) -> Any:
        if self._client is None:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(self.tracking_uri)
            client = MlflowClient()
            experiment = client.get_experiment_by_name(self.experiment)
            if experiment is None:
                root = Path(self.artifact_root).resolve()
                self._experiment_id = client.create_experiment(
                    self.experiment, artifact_location=root.as_uri()
                )
            else:
                self._experiment_id = str(experiment.experiment_id)
            self._client = client
        return self._client


def _params(values: Mapping[str, Any] | None) -> dict[str, str]:
    encoded: dict[str, str] = {}
    for key, value in dict(values or {}).items():
        if isinstance(value, (str, int, float, bool)):
            text = str(value)
        else:
            text = json.dumps(value, sort_keys=True, default=str)
        encoded[_clean(key)] = text
    return encoded


def _tags(values: Mapping[str, Any] | None) -> dict[str, str]:
    return {_clean(key): str(value) for key, value in dict(values or {}).items()}


def _metrics(values: Mapping[str, Any] | None) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in dict(values or {}).items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            metrics[_clean(key)] = number
    return metrics


def _clean(name: str) -> str:
    return _ALLOWED_CHARACTERS.sub("_", str(name))[:250]
