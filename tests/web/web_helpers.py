"""Offline agent stubs and request helpers for the web tests.

Kept in a uniquely named module (not ``conftest``) so the graph suite's own
``conftest`` helpers cannot be shadowed when the whole test suite runs together.
"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from neuralpilot.web.manager import RunManager

__all__ = [
    "ScriptedCaller",
    "plan_payload",
    "reflection_payload",
    "requirement_payload",
    "upload_dataset",
    "wait_for",
]


class ScriptedCaller:
    """Answer each agent schema from its own queue, in call order."""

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
        self.calls: list[str] = []

    def __call__(self, prompt, schema, *, system=None, metadata=None):  # noqa: ARG002
        name = schema.__name__
        self.calls.append(name)
        queue = self.queues.setdefault(name, [])
        if not queue:
            raise AssertionError(f"unexpected {name} call: no reply is queued")
        reply = queue.pop(0)
        return reply if isinstance(reply, schema) else schema.model_validate(reply)


def requirement_payload(
    *,
    target: str = "churn",
    confidence: float = 0.93,
    problem_type: str = "classification",
    metric: str = "accuracy",
) -> dict[str, Any]:
    return {
        "target_column": target,
        "target_confidence": confidence,
        "problem_type": problem_type,
        "constraint_weights": {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15},
        "weight_confidence": 0.85,
        "assumptions": [],
        "primary_metric": metric,
        "constraints": [],
    }


def plan_payload(
    *,
    model: str = "LinearModel",
    encoder: str = "OrdinalEncoder",
    scaler: str = "StandardScaler",
    tuning: str = "NoTuning",
    trials: int = 0,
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
        "feature_engineering": [],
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


def upload_dataset(client: TestClient, path) -> dict[str, Any]:
    """Upload a CSV and return the validated dataset record."""
    with path.open("rb") as handle:
        response = client.post(
            "/api/datasets",
            files={"file": (path.name, handle, "text/csv")},
        )
    assert response.status_code == 201, response.text
    return response.json()


def wait_for(manager: RunManager, run_id: str, timeout: float = 240.0) -> dict[str, Any]:
    """Wait for the run's worker and return its final or paused state."""
    state = manager.wait(run_id, timeout)
    assert state is not None, f"run {run_id} disappeared"
    return state
