"""Reusable exceptions for every failure the project raises deliberately.

The reference defines its exceptions next to the module that raises them
(``DatasetLoadError`` in the loader, ``LLMJSONError`` in the LLM client). They
are collected here so each phase raises one consistent family, the web layer can
map them to HTTP statuses, and the graph can turn them into a failed run without
importing engine or agent modules. Keeping this module dependency-free is what
prevents circular imports: nothing here imports the rest of the package.

Each error also inherits the builtin it used to be (``ValueError`` for
unusable input, ``RuntimeError`` for a failed operation), so existing
``except ValueError`` / ``except RuntimeError`` handlers keep working.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DatasetError",
    "DatasetLoadError",
    "ExecutionError",
    "InvalidPlanError",
    "InvalidTargetError",
    "LLMError",
    "LLMJSONError",
    "LLMNotConfiguredError",
    "LLMTransportError",
    "NeuralPilotError",
    "RepositoryError",
    "TrainingError",
    "UnsupportedComponentError",
]


class NeuralPilotError(Exception):
    """Base class for every error the project raises on purpose.

    ``code`` is a stable machine-readable identifier, ``details`` carries the
    structured context (run id, column, component, ...) and ``to_dict()`` is the
    shape the web layer and the structured logs serialise.
    """

    code = "neuralpilot_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


# --- Datasets ------------------------------------------------------------------


class DatasetError(NeuralPilotError, ValueError):
    """The uploaded data cannot be used as given."""

    code = "dataset_error"


class DatasetLoadError(DatasetError):
    """The file could not be read at all (encoding, delimiter, shape, header)."""

    code = "dataset_load_error"


class InvalidTargetError(DatasetError):
    """The target column is missing, unusable for the task, or duplicated."""

    code = "invalid_target"


# --- Plans and components -------------------------------------------------------


class InvalidPlanError(NeuralPilotError, ValueError):
    """A plan failed verification or cannot be resolved into an executable one."""

    code = "invalid_plan"


class UnsupportedComponentError(NeuralPilotError, ValueError):
    """A requested component is not registered and has no usable alternative."""

    code = "unsupported_component"

    def __init__(
        self,
        component: str,
        *,
        category: str | None = None,
        message: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.component = component
        self.category = category
        text = message or (
            f"Component '{component}' is not available"
            + (f" in category '{category}'" if category else "")
        )
        resolved = {"component": component, **(details or {})}
        if category:
            resolved.setdefault("category", category)
        super().__init__(text, details=resolved)


# --- Execution ------------------------------------------------------------------


class ExecutionError(NeuralPilotError, RuntimeError):
    """An attempt could not be executed (unexpected engine failure)."""

    code = "execution_error"


class TrainingError(ExecutionError):
    """Fitting or tuning an estimator failed, or produced no usable model."""

    code = "training_error"


# --- Experiment store ------------------------------------------------------------


class RepositoryError(NeuralPilotError, RuntimeError):
    """The SQLite experiment store could not be opened, read or written."""

    code = "repository_error"


# --- LLM ------------------------------------------------------------------------


class LLMError(NeuralPilotError, RuntimeError):
    """Base class for agent-side model calls; never raised by the engine."""

    code = "llm_error"


class LLMNotConfiguredError(LLMError):
    """No provider/token/model is configured for the selected LLM source."""

    code = "llm_not_configured"


class LLMJSONError(LLMError):
    """The model's reply could not be repaired into valid structured output."""

    code = "llm_json_error"


class LLMTransportError(LLMError):
    """The provider call failed after the retries allowed by the transport."""

    code = "llm_transport_error"
