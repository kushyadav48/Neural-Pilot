"""LangChain transport: structured output, JSON repair, retries and tracing.

Every test replaces the chat model with `FakeModel`, so the suite exercises the
validation, repair and retry logic without a provider, a token or a network call.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from neuralpilot import config, llm_langchain
from neuralpilot.errors import LLMJSONError, LLMNotConfiguredError, LLMTransportError


class Reply(BaseModel):
    target_column: str
    target_confidence: float


class FakeModel:
    """A chat model whose provider answers are queued by the test."""

    def __init__(self, *, structured=(), replies=(), errors=(), structured_error=None):
        self.structured = list(structured)
        self.replies = list(replies)
        self.errors = list(errors)
        self.structured_error = structured_error
        self.structured_calls: list[tuple[object, str]] = []
        self.calls: list[list] = []
        self.configs: list[dict | None] = []

    def _next_error(self) -> None:
        if self.errors:
            raise self.errors.pop(0)

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        self.configs.append(config)
        self._next_error()
        if not self.replies:
            raise AssertionError("unexpected plain invoke")
        return AIMessage(content=self.replies.pop(0))

    def with_structured_output(self, schema, *, method="function_calling"):
        self.structured_calls.append((schema, method))
        if self.structured_error is not None:
            raise self.structured_error
        model = self

        class Structured:
            def invoke(self, messages, config=None):
                model.calls.append(messages)
                model.configs.append(config)
                model._next_error()
                if not model.structured:
                    raise AssertionError("unexpected structured invoke")
                return model.structured.pop(0)

        return Structured()


def payload(**overrides) -> dict:
    values = {"target_column": "churn", "target_confidence": 0.9}
    values.update(overrides)
    return values


@pytest.fixture(autouse=True)
def auto_mode(monkeypatch):
    """Every test starts from the documented defaults for the HF source."""
    monkeypatch.setattr(config, "LLM_STRUCTURED_OUTPUT", "auto")
    monkeypatch.setattr(config, "LLM_SOURCE", "huggingface")
    monkeypatch.setattr(config, "LLM_STRUCTURED_METHOD", "function_calling")


def test_the_provider_structured_output_is_validated_into_the_schema():
    model = FakeModel(structured=[payload()])

    reply = llm_langchain.call_structured("prompt", Reply, model=model)

    assert isinstance(reply, Reply) and reply.target_confidence == pytest.approx(0.9)
    schema, method = model.structured_calls[0]
    assert method == "function_calling"
    assert schema["title"] == "Reply"


def test_a_structured_failure_falls_back_to_the_json_repair_loop():
    model = FakeModel(
        structured_error=NotImplementedError("tool calling is not supported"),
        replies=['```json\n{"target_column": "churn", "target_confidence": 0.8}\n```'],
    )

    reply = llm_langchain.call_structured("prompt", Reply, model=model)

    assert reply.target_column == "churn"
    assert reply.target_confidence == pytest.approx(0.8)
    assert len(model.calls) == 1


def test_unparseable_json_is_sent_back_with_the_error():
    model = FakeModel(
        structured_error=ValueError("no structure"),
        replies=["I cannot help", '{"target_column": "churn", "target_confidence": 0.7}'],
    )

    reply = llm_langchain.call_structured("prompt", Reply, model=model)

    assert reply.target_confidence == pytest.approx(0.7)
    second_prompt = model.calls[1][-1].content
    assert "the reply contained no JSON object" in second_prompt


def test_a_schema_validation_error_is_sent_back_for_one_repair():
    model = FakeModel(
        structured_error=ValueError("no structure"),
        replies=[
            '{"target_column": "churn"}',
            '{"target_column": "churn", "target_confidence": 0.6}',
        ],
    )

    reply = llm_langchain.call_structured("prompt", Reply, model=model)

    assert reply.target_confidence == pytest.approx(0.6)
    assert "target_confidence" in model.calls[1][-1].content


def test_json_that_never_validates_raises():
    model = FakeModel(structured_error=ValueError("no structure"), replies=["nope", "still nope"])

    with pytest.raises(LLMJSONError):
        llm_langchain.call_structured("prompt", Reply, model=model)


def test_on_never_falls_back_to_the_repair_loop(monkeypatch):
    monkeypatch.setattr(config, "LLM_STRUCTURED_OUTPUT", "on")
    model = FakeModel(
        structured_error=ValueError("provider refused"),
        replies=['{"target_column": "churn", "target_confidence": 0.5}'],
    )

    with pytest.raises(LLMJSONError):
        llm_langchain.call_structured("prompt", Reply, model=model)

    assert model.calls == []


def test_off_always_uses_the_json_repair_loop(monkeypatch):
    monkeypatch.setattr(config, "LLM_STRUCTURED_OUTPUT", "off")
    model = FakeModel(replies=['{"target_column": "churn", "target_confidence": 0.4}'])

    reply = llm_langchain.call_structured("prompt", Reply, model=model)

    assert reply.target_confidence == pytest.approx(0.4)
    assert model.structured_calls == []


def test_transport_failures_are_retried_with_exponential_backoff(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm_langchain.time, "sleep", sleeps.append)
    model = FakeModel(
        structured=[payload()],
        errors=[ConnectionError("down"), TimeoutError("slow")],
    )

    reply = llm_langchain.call_structured("prompt", Reply, model=model)

    assert reply.target_column == "churn"
    assert sleeps == pytest.approx([1.0, 2.0])
    assert len(model.calls) == 3


def test_a_persistent_transport_failure_raises(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm_langchain.time, "sleep", sleeps.append)
    model = FakeModel(
        structured=[payload()],
        errors=[ConnectionError("down")] * config.LLM_TRANSPORT_RETRIES,
    )

    with pytest.raises(LLMTransportError) as caught:
        llm_langchain.call_structured("prompt", Reply, model=model)

    assert caught.value.details["attempts"] == config.LLM_TRANSPORT_RETRIES
    assert len(model.calls) == config.LLM_TRANSPORT_RETRIES
    assert len(sleeps) == config.LLM_TRANSPORT_RETRIES - 1


def test_a_missing_token_raises_before_any_call(monkeypatch):
    llm_langchain.reset_chat_model()
    monkeypatch.setattr(llm_langchain.config, "LLM_SOURCE", "huggingface")
    monkeypatch.setattr(config, "LLM_CONFIG", config.LLMConfig(api_key=None))

    with pytest.raises(LLMNotConfiguredError):
        llm_langchain.chat_model()

    llm_langchain.reset_chat_model()


def test_tracing_names_the_run_and_carries_ids_only(monkeypatch):
    monkeypatch.setattr(config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(config, "LANGSMITH_PROJECT", "neuralpilot-test")
    model = FakeModel(structured=[payload()])

    llm_langchain.call_structured(
        "prompt text that must not be traced",
        Reply,
        model=model,
        metadata={"agent": "requirement", "run_id": "run-1"},
    )

    trace = model.configs[0]
    assert trace["run_name"] == "neuralpilot.requirement"
    assert trace["metadata"]["run_id"] == "run-1"
    assert trace["metadata"]["project"] == "neuralpilot-test"
    assert all("prompt text" not in str(value) for value in trace["metadata"].values())
    assert trace["tags"] == ["neuralpilot", config.LLM_SOURCE]


def test_tracing_is_not_attached_when_it_is_off(monkeypatch):
    monkeypatch.setattr(config, "LANGSMITH_TRACING", False)
    model = FakeModel(structured=[payload()])

    llm_langchain.call_structured("prompt", Reply, model=model)

    assert model.configs[0] is None


def test_the_structured_method_follows_the_configured_value(monkeypatch):
    monkeypatch.setattr(config, "LLM_STRUCTURED_METHOD", "none")
    assert llm_langchain.structured_method() == "none"

    monkeypatch.setattr(config, "LLM_STRUCTURED_METHOD", "json_schema")
    assert llm_langchain.structured_method() == "json_schema"

    monkeypatch.setattr(config, "LLM_STRUCTURED_METHOD", "not-a-method")
    assert llm_langchain.structured_method() == "none"
