"""Shared test setup.

Sets ``NEURALPILOT_DOTENV=off`` before the package is imported, so a developer's
``.env`` (LLM source, keys, budgets) can never change what the suite measures,
and redirects every runtime store to a per-test directory.

The web fixtures live here rather than in ``tests/web/conftest.py``: pytest names
every conftest module ``conftest``, and a second one would shadow the graph
suite's helper module for its own ``from conftest import ...`` calls.
"""

import csv
import os
from pathlib import Path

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


# --- Web application fixtures ---------------------------------------------------


def _write_web_dataset(path: Path) -> Path:
    """A small classification dataset: two numeric features and one category."""
    cities = ("Delhi", "Mumbai", "Pune")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["age", "income", "city", "churn"])
        for index in range(120):
            age = 18 + (index * 7) % 55
            income = 18_000 + (index * 911) % 90_000
            city = cities[index % 3]
            churn = 1 if (age * 3 + index) % 5 in (0, 2) else 0
            writer.writerow([age, income, city, churn])
    return path


@pytest.fixture
def web_dataset_path(tmp_path: Path) -> Path:
    return _write_web_dataset(tmp_path / "churn.csv")


@pytest.fixture
def web_client(tmp_path: Path):
    """Build a TestClient around a RunManager on the test's isolated stores."""
    from fastapi.testclient import TestClient

    from neuralpilot.engine.runner import run_plan
    from neuralpilot.graph.context import RunContext
    from neuralpilot.orchestrator import Orchestrator
    from neuralpilot.web.app import create_app
    from neuralpilot.web.manager import RunManager

    clients: list[TestClient] = []
    managers: list[RunManager] = []

    def build(*, caller=None, executor=None, explain: bool = False):
        def context_factory() -> RunContext:
            return RunContext(llm=caller, executor=executor or run_plan, explain=explain)

        manager = RunManager(
            context_factory=context_factory,
            orchestrator_factory=lambda context: Orchestrator(
                context=context, checkpointer_path=config.GRAPH_DB_PATH
            ),
            meta_dir=tmp_path / "web-runs",
        )
        application = create_app(manager=manager, data_dir=tmp_path / "uploads")
        client = TestClient(application)
        clients.append(client)
        managers.append(manager)
        return client, manager

    yield build
    for manager in managers:
        manager.close()
    for client in clients:
        client.close()
