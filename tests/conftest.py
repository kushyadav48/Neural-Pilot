"""Shared test setup.

Sets ``NEURALPILOT_DOTENV=off`` before the package is imported, so a developer's
``.env`` (LLM source, keys, budgets) can never change what the suite measures,
and redirects every runtime store to a per-test directory.
"""

import os

import pytest

# Must happen before `neuralpilot.config` is imported below.
os.environ.setdefault("NEURALPILOT_DOTENV", "off")
# The suite never traces to LangSmith, even on a developer's machine that does.
os.environ.setdefault("LANGSMITH_TRACING", "false")

from neuralpilot import config  # noqa: E402

assert not config.DOTENV_LOADED, "tests must run without .env; NEURALPILOT_DOTENV was overridden"


@pytest.fixture(autouse=True)
def isolated_run_storage(tmp_path, monkeypatch):
    """Graph checkpoints, experiment logs, models and MLflow stores go to a
    per-test directory, never runs/. MLflow is off unless a test turns it on
    for its own store."""
    monkeypatch.setattr(config, "GRAPH_DB_PATH", tmp_path / "graph.sqlite3")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "experiments.sqlite3")
    monkeypatch.setattr(config, "ACCOUNTS_DB_PATH", tmp_path / "accounts.sqlite3")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "MLFLOW_ENABLED", False)
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    monkeypatch.setattr(config, "KNOWLEDGE_DIR", tmp_path / "knowledge")
    yield
