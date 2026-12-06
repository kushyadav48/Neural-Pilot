"""Fixtures for the orchestration tests.

The whole graph runs offline: a `ScriptedCaller` stands in for the LLM
transport (one queue per Pydantic schema), the dataset is a small synthetic
CSV, and every runtime store is already redirected to ``tmp_path`` by the
top-level ``conftest``. The execution engine is the real one; tests that need
to control measured outcomes inject their own executor.
"""

from __future__ import annotations

import csv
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
    "suggestion_payload",
]


class ScriptedCaller:
    """A `StructuredCaller` answering each schema from its own queue.

    It records every prompt and schema name, so a test can assert the order of
    the agent calls and inspect what the planner was told. An exhausted queue
    raises, which turns an unexpected extra agent call into a test failure
    instead of a silently repeated reply.
    """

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
        self.metadata: list[dict] = []

    def __call__(self, prompt, schema, *, system=None, metadata=None):
        name = schema.__name__
        self.prompts.append(prompt)
        self.calls.append(name)
        self.metadata.append(dict(metadata or {}))
        queue = self.queues.setdefault(name, [])
        if not queue:
            raise AssertionError(f"unexpected {name} call: no reply is queued")
        reply = queue.pop(0)
        return reply if isinstance(reply, schema) else schema.model_validate(reply)


class PlanFailureCaller(ScriptedCaller):
    """Answers the requirement normally and fails every planning call."""

    def __call__(self, prompt, schema, *, system=None, metadata=None):
        if schema.__name__ == "PlanSpec":
            self.prompts.append(prompt)
            self.calls.append("PlanSpec")
            raise RuntimeError("the planning provider is unavailable")
        return super().__call__(prompt, schema, system=system, metadata=metadata)


def requirement_payload(
    *,
    target: str = "churn",
    confidence: float = 0.93,
    problem_type: str = "classification",
    metric: str = "accuracy",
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


def suggestion_payload(*, category: str = "model_family", component: str = "DecisionTree") -> dict:
    return {"category": category, "component": component, "params": {}, "rationale": "a change"}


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


def _write_dataset(path: Path, *, sparse_target: bool = False) -> Path:
    cities = ("Delhi", "Mumbai", "Pune")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["age", "income", "city", "churn"])
        for index in range(120):
            age = 18 + (index * 7) % 55
            income = 18_000 + (index * 911) % 90_000
            city = cities[index % 3]
            if sparse_target and index >= 24:
                churn = ""
            else:
                churn = 1 if (age * 3 + index) % 5 in (0, 2) else 0
            writer.writerow([age, income, city, churn])
    return path


@pytest.fixture
def dataset_path(tmp_path: Path) -> Path:
    """A small classification dataset: two numeric features and one category."""
    return _write_dataset(tmp_path / "churn.csv")


@pytest.fixture
def sparse_target_dataset(tmp_path: Path) -> Path:
    """The same dataset with 80% of the target missing, so verification fails."""
    return _write_dataset(tmp_path / "sparse.csv", sparse_target=True)


@pytest.fixture
def make_orchestrator():
    """Build orchestrators on the test's checkpoint store and close them after."""
    created: list[Orchestrator] = []

    def build(
        *,
        caller: ScriptedCaller | None = None,
        executor: Any | None = None,
        context: RunContext | None = None,
    ) -> Orchestrator:
        active = context or RunContext(llm=caller, executor=executor or run_plan)
        orchestrator = Orchestrator(
            context=active, checkpointer_path=config.GRAPH_DB_PATH
        )
        created.append(orchestrator)
        return orchestrator

    yield build
    for orchestrator in created:
        orchestrator.close()


@pytest.fixture
def start_run(make_orchestrator, dataset_path):
    """Create a run with scripted replies and run it to its end or first pause."""

    def start(
        *,
        requirement: dict | None = None,
        plans: tuple[dict, ...] | list[dict] = (),
        reflections: tuple[dict, ...] | list[dict] = (),
        caller: ScriptedCaller | None = None,
        executor: Any | None = None,
        dataset: Path | None = None,
        goal: str = "predict which customers will churn",
        **options: Any,
    ):
        active = caller or ScriptedCaller(
            requirement=requirement, plans=plans, reflections=reflections
        )
        orchestrator = make_orchestrator(caller=active, executor=executor)
        created = orchestrator.create_run(dataset or dataset_path, goal, **options)
        state = orchestrator.run_to_completion(created["run_id"])
        return orchestrator, active, state

    return start
