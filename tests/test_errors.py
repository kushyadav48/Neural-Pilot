"""The shared exception hierarchy.

Two properties matter for later phases: every deliberate failure is catchable as
`NeuralPilotError`, and it still is the builtin the reference raised, so existing
`except ValueError` / `except RuntimeError` handlers keep working.
"""

import pytest

from neuralpilot.errors import (
    DatasetError,
    DatasetLoadError,
    ExecutionError,
    InvalidPlanError,
    InvalidTargetError,
    LLMError,
    LLMJSONError,
    LLMNotConfiguredError,
    LLMTransportError,
    NeuralPilotError,
    TrainingError,
    UnsupportedComponentError,
)

ERRORS = [
    DatasetLoadError,
    InvalidTargetError,
    InvalidPlanError,
    UnsupportedComponentError,
    TrainingError,
    LLMNotConfiguredError,
    LLMJSONError,
    LLMTransportError,
]


@pytest.mark.parametrize("error", ERRORS)
def test_every_error_is_a_neuralpilot_error(error):
    assert issubclass(error, NeuralPilotError)


@pytest.mark.parametrize(
    ("error", "builtin"),
    [
        (DatasetLoadError, ValueError),
        (InvalidTargetError, ValueError),
        (InvalidPlanError, ValueError),
        (UnsupportedComponentError, ValueError),
        (TrainingError, RuntimeError),
        (LLMJSONError, RuntimeError),
        (LLMTransportError, RuntimeError),
    ],
)
def test_errors_keep_the_builtin_they_replace(error, builtin):
    assert issubclass(error, builtin)


def test_hierarchy_groups_the_failure_modes():
    assert issubclass(DatasetLoadError, DatasetError)
    assert issubclass(InvalidTargetError, DatasetError)
    assert issubclass(TrainingError, ExecutionError)
    for error in (LLMNotConfiguredError, LLMJSONError, LLMTransportError):
        assert issubclass(error, LLMError)


def test_the_base_class_catches_every_child():
    with pytest.raises(NeuralPilotError):
        raise TrainingError("estimator failed")
    with pytest.raises(ValueError):
        raise InvalidPlanError("no usable plan")


def test_error_codes_are_stable_identifiers():
    codes = [error("message").code for error in ERRORS]
    assert codes == [
        "dataset_load_error",
        "invalid_target",
        "invalid_plan",
        "unsupported_component",
        "training_error",
        "llm_not_configured",
        "llm_json_error",
        "llm_transport_error",
    ]
    assert NeuralPilotError("x").code == "neuralpilot_error"


def test_details_are_copied_and_serialized():
    source = {"run_id": "run-1"}
    error = DatasetLoadError("could not decode", details=source)
    source["run_id"] = "mutated"
    assert error.details == {"run_id": "run-1"}
    assert error.to_dict() == {
        "code": "dataset_load_error",
        "message": "could not decode",
        "details": {"run_id": "run-1"},
    }
    assert str(error) == "could not decode"


def test_an_error_without_details_omits_them_from_its_payload():
    assert InvalidTargetError("no target").to_dict() == {
        "code": "invalid_target",
        "message": "no target",
    }


def test_unsupported_component_names_the_component_and_category():
    error = UnsupportedComponentError("LightGBM", category="model_family")
    assert error.component == "LightGBM" and error.category == "model_family"
    assert str(error) == "Component 'LightGBM' is not available in category 'model_family'"
    assert error.details == {"component": "LightGBM", "category": "model_family"}
    assert UnsupportedComponentError("PCA", message="custom").details == {"component": "PCA"}
