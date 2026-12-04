"""Neural Pilot: four reasoning agents plan, a deterministic engine executes.

The LLM never writes or executes code. It selects and parametrizes trusted
components from scikit-learn, XGBoost, CatBoost, Optuna and SHAP; the
execution engine performs the work and records every step.

Phase 0 keeps this module to process setup only: the package version, the
logging configuration and the console entry point. The agents, the execution
engine, the LangGraph orchestration and the web app arrive in later phases.
"""

from __future__ import annotations

import logging
import os

__version__ = "0.1.0"

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
DEFAULT_LOG_LEVEL = "INFO"


def resolve_log_level(level: str | None = None) -> int:
    """Map a level name to a `logging` level.

    An unset name falls back to ``NEURALPILOT_LOG_LEVEL`` and then to INFO. An
    unknown name is also treated as INFO: a typo in the variable must not stop
    the server from starting.
    """
    name = (level or os.environ.get("NEURALPILOT_LOG_LEVEL", DEFAULT_LOG_LEVEL)).strip().upper()
    return logging.getLevelNamesMapping().get(name, logging.INFO)


def configure_logging(level: str | None = None, *, force: bool = False) -> int:
    """Configure the root logger once, using the project's single format.

    Returns the effective root level. Call it before anything logs; importing
    the package deliberately has no logging side effect.
    """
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


__all__ = ["LOG_FORMAT", "configure_logging", "main", "resolve_log_level"]
