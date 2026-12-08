"""Fixtures for the Phase 9 end-to-end audit suite.

These tests exercise the real orchestration graph and the real execution engine
on generated CSVs. Only the LLM transport is scripted: `ScriptedCaller` answers
each Pydantic schema from its own queue, exactly as the offline graph tests do.
Runtime stores are redirected to ``tmp_path`` by the top-level ``conftest``.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import pytest

from neuralpilot import config
from neuralpilot.engine.runner import run_plan
from neuralpilot.graph.context import RunContext
from neuralpilot.orchestrator import Orchestrator

__all__ = [
    "ScriptedCaller",
    "plan_payload",
    "reflection_payload",
    "requirement_payload",
]


class ScriptedCaller:
    """A `StructuredCaller` that answers each schema from its own queue."""

    def __init__(
        self,
        *,
        requirement: dict | None = None,
        plans: tuple[dict, ...] | list[dict] = (),
        reflections: tuple[dict, ...] | list[dict] = (),
    ) -> None:
        self.queues: dict[str, list[dict]] = {
            "RequirementSpec": [requirement] if requirement is not None else [],
            "PlanSpec": list(plans),
            "ReflectionOutput": list(reflections),
        }
        self.prompts: list[str] = []
        self.calls: list[str] = []

    def __call__(self, prompt, schema, *, system=None, metadata=None):
        name = schema.__name__
        self.prompts.append(prompt)
        self.calls.append(name)
        queue = self.queues.setdefault(name, [])
        if not queue:
            raise AssertionError(f"unexpected {name} call: no reply is queued")
        reply = queue.pop(0)
        return reply if isinstance(reply, schema) else schema.model_validate(reply)


def requirement_payload(
    *,
    target: str = "churn",
    confidence: float = 0.94,
    problem_type: str = "classification",
    metric: str = "f1_weighted",
    constraints: tuple[dict, ...] | list[dict] = (),
) -> dict[str, Any]:
    return {
        "target_column": target,
        "target_confidence": confidence,
        "problem_type": problem_type,
        "constraint_weights": {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        "weight_confidence": 0.85,
        "assumptions": [],
        "primary_metric": metric,
        "constraints": list(constraints),
    }


def plan_payload(
    *,
    model: str = "LinearModel",
    encoder: str = "OrdinalEncoder",
    scaler: str = "StandardScaler",
    tuning: str = "NoTuning",
    trials: int = 0,
    feature_engineering: tuple[dict, ...] | list[dict] = (),
) -> dict[str, Any]:
    return {
        "preprocessing": [
            {
                "category": "encoder",
                "component": encoder,
                "params": {},
                "rationale": "the dataset has categorical features",
            },
            {
                "category": "scaler",
                "component": scaler,
                "params": {},
                "rationale": "the dataset has numeric features",
            },
        ],
        "feature_engineering": list(feature_engineering),
        "model_family": model,
        "tuning": {"component": tuning, "n_trials": trials, "rationale": "search budget"},
        "rationale": f"{model} with {tuning}",
    }


def reflection_payload(
    *,
    weakest: str = "hyperparameters",
    action: str = "none",
    suggestions: tuple[dict, ...] | list[dict] = (),
    rationale: str = "nothing worth another iteration",
) -> dict[str, Any]:
    return {
        "weakest_block": weakest,
        "rationale": rationale,
        "diagnosis": rationale,
        "proposed_action": action,
        "suggestions": list(suggestions),
        "expected_effect": "",
        "confidence": 0.5,
    }


# --- Datasets ---------------------------------------------------------------------


def _write(path: Path, header: list[str], rows: list[list[Any]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture
def classification_dataset(tmp_path: Path) -> Path:
    """120 rows: two numeric features, one category, a binary target."""
    cities = ("Delhi", "Mumbai", "Pune")
    rows = []
    for index in range(120):
        age = 18 + (index * 7) % 55
        income = 18_000 + (index * 911) % 90_000
        churn = 1 if (age * 3 + index) % 5 in (0, 2) else 0
        rows.append([age, income, cities[index % 3], churn])
    return _write(tmp_path / "churn.csv", ["age", "income", "city", "churn"], rows)


@pytest.fixture
def regression_dataset(tmp_path: Path) -> Path:
    """160 rows with a numeric target generated from the features."""
    rows = []
    for index in range(160):
        x1 = round(0.5 + (index % 37) * 0.25, 4)
        x2 = (index * 13) % 100 / 10
        x3 = (index % 7) - 3
        y = round(4.0 * x1 + 0.8 * x2 + 0.5 * x3 + (index % 5) * 0.1, 4)
        rows.append([x1, x2, x3, y])
    return _write(
        tmp_path / "yield.csv", ["soil", "rainfall", "fertilizer", "yield_kg"], rows
    )


@pytest.fixture
def missing_values_dataset(tmp_path: Path) -> Path:
    """A classification dataset with blank feature cells."""
    cities = ("Delhi", "Mumbai", "Pune", None)
    rows = []
    for index in range(150):
        age = 20 + (index * 5) % 50
        income = 20_000 + (index * 733) % 80_000
        if index % 6 == 0:
            age = ""
        if index % 9 == 0:
            income = ""
        churn = 1 if (index * 3) % 4 in (0, 1) else 0
        rows.append([age, income, cities[index % 4] or "", churn])
    return _write(tmp_path / "missing.csv", ["age", "income", "city", "churn"], rows)


@pytest.fixture
def imbalanced_dataset(tmp_path: Path) -> Path:
    """190 majority rows against 10 minority rows, with no separable signal."""
    rng = random.Random(7)
    rows = []
    for _index in range(200):
        signal = round(rng.random(), 6)
        noise = round(rng.uniform(0, 100), 6)
        label = "rare" if rng.random() < 0.05 else "common"
        rows.append([signal, noise, label])
    return _write(tmp_path / "imbalanced.csv", ["signal", "noise", "outcome"], rows)


@pytest.fixture
def high_cardinality_dataset(tmp_path: Path) -> Path:
    """300 rows whose categorical feature has 40 distinct values."""
    rows = []
    for index in range(300):
        x = round((index % 60) / 10, 4)
        city = f"city_{index % 40:02d}"
        label = 1 if x >= 3.0 else 0
        rows.append([x, city, label])
    return _write(tmp_path / "wide.csv", ["spend", "city", "converted"], rows)


@pytest.fixture
def small_dataset(tmp_path: Path) -> Path:
    """44 rows: enough for a split, small enough to stress the guardrails."""
    rows = []
    for index in range(44):
        x = round(0.1 + index * 0.2, 4)
        label = 1 if index % 3 == 0 else 0
        rows.append([x, index % 5, label])
    return _write(tmp_path / "small.csv", ["reading", "visits", "target"], rows)


@pytest.fixture
def large_dataset(tmp_path: Path) -> Path:
    """6,000 rows with six numeric features and a numeric target."""
    rows = []
    for index in range(6000):
        a = (index * 17) % 1000 / 100
        b = (index * 31) % 700 / 100
        c = (index * 7) % 50
        d = (index % 13) - 6
        e = (index * 3) % 11
        f = index % 2
        y = round(2.5 * a - 1.2 * b + 0.3 * c + 0.05 * e + f * 0.4, 6)
        rows.append([a, b, c, d, e, f, y])
    return _write(
        tmp_path / "large.csv",
        ["a", "b", "c", "d", "e", "f", "outcome"],
        rows,
    )


@pytest.fixture
def leaky_dataset(tmp_path: Path) -> Path:
    """A classification dataset with an exact copy of the target."""
    rows = []
    for index in range(150):
        x = round((index % 30) / 10, 4)
        y = 1 if x >= 1.5 else 0
        rows.append([x, index % 7, y, y])
    return _write(
        tmp_path / "leaky.csv",
        ["engagement", "region", "churn", "churn_after_call"],
        rows,
    )


# --- Orchestration ------------------------------------------------------------------


@pytest.fixture
def make_orchestrator():
    """Build orchestrators on the test's checkpoint store and close them after."""
    created: list[Orchestrator] = []

    def build(
        *,
        caller: Any | None = None,
        executor: Any | None = None,
        context: RunContext | None = None,
    ) -> Orchestrator:
        active = context or RunContext(llm=caller, executor=executor or run_plan)
        orchestrator = Orchestrator(context=active, checkpointer_path=config.GRAPH_DB_PATH)
        created.append(orchestrator)
        return orchestrator

    yield build
    for orchestrator in created:
        orchestrator.close()


@pytest.fixture
def run_workflow(make_orchestrator):
    """Create and run one workflow to its end or first pause."""

    def run(
        *,
        dataset: Path,
        caller: ScriptedCaller | None = None,
        executor: Any | None = None,
        goal: str = "predict which customers will churn",
        **options: Any,
    ):
        active = caller or ScriptedCaller()
        orchestrator = make_orchestrator(caller=active, executor=executor)
        created = orchestrator.create_run(dataset, goal, **options)
        state = orchestrator.run_to_completion(created["run_id"])
        return orchestrator, active, state

    return run
