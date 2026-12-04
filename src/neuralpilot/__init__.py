"""Neural Pilot: four reasoning agents plan, a deterministic engine executes.

The LLM never writes or executes code. It selects and parametrizes trusted
components from scikit-learn, XGBoost, CatBoost, Optuna and SHAP; the
execution engine performs the work and records every step.

This module holds process setup only: the package version, the logging
configuration and the console entry point. The contracts, state, agents, engine,
orchestration and web app live in their own modules.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime

__version__ = "0.1.0"

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
DEFAULT_LOG_LEVEL = "INFO"
# Set to "on"/"1"/"true" to emit one JSON object per record instead of log text.
LOG_JSON_ENV = "NEURALPILOT_LOG_JSON"
# Extra keys a caller attaches with ``logger.info(msg, extra={...})``. The JSON
# formatter copies them to the top level so a run's records stay queryable.
STRUCTURED_FIELDS = ("run_id", "node", "iteration", "component", "attempt")


def resolve_log_level(level: str | None = None) -> int:
    """Map a level name to a `logging` level.

    An unset name falls back to ``NEURALPILOT_LOG_LEVEL`` and then to INFO. An
    unknown name is also treated as INFO: a typo in the variable must not stop
    the server from starting.
    """
    name = (level or os.environ.get("NEURALPILOT_LOG_LEVEL", DEFAULT_LOG_LEVEL)).strip().upper()
    return logging.getLevelNamesMapping().get(name, logging.INFO)


def structured_logging_enabled(value: bool | None = None) -> bool:
    """Whether records are emitted as JSON. An explicit value wins over the env."""
    if value is not None:
        return value
    return os.environ.get(LOG_JSON_ENV, "off").strip().lower() in ("on", "1", "true")


class JsonFormatter(logging.Formatter):
    """Render a record as one JSON object with a stable set of keys.

    ``timestamp``, ``level``, ``logger`` and ``message`` are always present;
    the fields in `STRUCTURED_FIELDS` are added when the caller supplied them,
    and an attached traceback is rendered as ``exception``.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in STRUCTURED_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(
    level: str | None = None, *, force: bool = False, json_output: bool | None = None
) -> int:
    """Configure the root logger once and return the effective level.

    Text output uses the project's single `LOG_FORMAT`; structured output writes
    one JSON object per record (see `JsonFormatter`). Call it before anything
    logs; importing the package deliberately has no logging side effect.
    """
    if structured_logging_enabled(json_output):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logging.basicConfig(level=resolve_log_level(level), handlers=[handler], force=force)
    else:
        logging.basicConfig(level=resolve_log_level(level), format=LOG_FORMAT, force=force)
    return logging.getLogger().level


def main() -> None:
    """Console entry point (``neuralpilot``): configure logging, then serve the UI."""
    from . import config

    configure_logging()
    logger = logging.getLogger(__name__)
    if config.DOTENV_LOADED:
        logger.info(
            "Loaded %d setting(s) from %s", len(config.DOTENV_LOADED), config.DOTENV_PATH
        )
    else:
        logger.info("No .env settings loaded (%s)", config.DOTENV_PATH)
    logger.info(
        "LLM source: %s, backend: %s (model %s)",
        config.LLM_SOURCE,
        config.LLM_BACKEND,
        config.active_llm_model(),
    )
    logger.info(
        "MLflow tracking: %s",
        f"on ({config.MLFLOW_TRACKING_URI})" if config.MLFLOW_ENABLED else "off",
    )
    logger.info("Candidates per iteration: %d", config.MAX_CANDIDATES)

    # Imported here so `import neuralpilot` stays cheap and dependency-light.
    import uvicorn

    uvicorn.run(
        "neuralpilot.web.app:app",
        host=os.environ.get("NEURALPILOT_HOST", "127.0.0.1"),
        port=int(os.environ.get("NEURALPILOT_PORT", "8000")),
    )


__all__ = [
    "LOG_FORMAT",
    "LOG_JSON_ENV",
    "STRUCTURED_FIELDS",
    "JsonFormatter",
    "configure_logging",
    "main",
    "resolve_log_level",
    "structured_logging_enabled",
]
