"""LangChain transport for every LLM call the four agents make (§8 item 7).

The agents depend on the `StructuredCaller` seam, not on LangChain: a call
hands over a prompt and a Pydantic schema and gets a validated model back.
This module is the default implementation, so a test passes its own caller and
never needs a token, a network connection or an API key.

Provider selection follows ``config.LLM_SOURCE``:

- ``huggingface`` (default) wraps ``HuggingFaceEndpoint`` in
  ``ChatHuggingFace`` and goes through Hugging Face Inference Providers;
- ``nvidia`` uses ``ChatNVIDIA``, hosted by default or self-hosted through
  ``NVIDIA_BASE_URL``.

Structured output has two paths, chosen by
``NEURALPILOT_LLM_STRUCTURED_OUTPUT``:

1. the provider's own structured output (``with_structured_output`` with the
   method from ``NEURALPILOT_LLM_STRUCTURED_METHOD``). The Pydantic class is
   sent as its JSON schema for tool calling, because that is the shape
   providers accept, and the reply is validated by Pydantic afterwards;
2. the JSON-repair loop: ask for one JSON object, parse it, validate it and,
   when either fails, send the exact error back for one more bounded attempt
   (``JSON_REPAIR_ATTEMPTS``).

``auto`` tries (1) and falls back to (2); ``on`` never falls back; ``off``
always uses (2).

Transport failures (anything ``invoke`` raises) are retried
``config.LLM_TRANSPORT_RETRIES`` times with exponential backoff and then
raised as ``LLMTransportError``. A reply that never validates raises
``LLMJSONError``. A missing token raises ``LLMNotConfiguredError`` before any
call is attempted.

Only metadata leaves the process with an agent call: the agents build their
prompts from column summaries and measured results. With ``LANGSMITH_TRACING``
on, each call is named and tagged, and its metadata is limited to ids (never
prompt text).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from typing import Any, Protocol

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from . import config
from .errors import LLMJSONError, LLMNotConfiguredError, LLMTransportError

__all__ = [
    "JSON_REPAIR_ATTEMPTS",
    "StructuredCaller",
    "build_chat_model",
    "call_structured",
    "chat_model",
    "reset_chat_model",
    "structured_method",
]

logger = logging.getLogger(__name__)

# One first reply plus one repair reply; never an unbounded retry loop.
JSON_REPAIR_ATTEMPTS = 2
_METHODS = ("function_calling", "json_schema", "none")
_MODEL: Any | None = None


class StructuredCaller(Protocol):
    """How the agents call a model: a prompt and a schema become a model."""

    def __call__[S: BaseModel](
        self,
        prompt: str,
        schema: type[S],
        *,
        system: str | None = ...,
        metadata: Mapping[str, Any] | None = ...,
    ) -> S: ...


# --- Provider selection ----------------------------------------------------------


def structured_method() -> str:
    """The provider structured-output method this run asks for, or ``"none"``.

    ``NEURALPILOT_LLM_STRUCTURED_OUTPUT=off`` disables provider structure
    entirely, so the JSON-repair loop is used for every call.
    """
    if config.LLM_STRUCTURED_OUTPUT.strip().lower() == "off":
        return "none"
    method = (config.LLM_STRUCTURED_METHOD or "none").strip().lower()
    return method if method in _METHODS else "none"


def build_chat_model() -> Any:
    """Build the LangChain chat model for ``config.LLM_SOURCE``.

    The reference's raw ``huggingface_hub`` client
    (``NEURALPILOT_LLM_BACKEND=hf``) is not rebuilt; that setting is recorded
    in a warning and the LangChain transport is used instead.
    """
    if config.LLM_BACKEND.strip().lower() != "langchain":
        logger.warning(
            "NEURALPILOT_LLM_BACKEND=%s is not rebuilt; using the LangChain transport",
            config.LLM_BACKEND,
        )
    if config.LLM_SOURCE == "nvidia":
        return _nvidia_model(config.NVIDIA_CONFIG)
    return _huggingface_model(config.LLM_CONFIG)


def _huggingface_model(settings: config.LLMConfig) -> Any:
    if not settings.api_key:
        raise LLMNotConfiguredError(
            "no Hugging Face token is configured: set HF_TOKEN "
            "(or select NEURALPILOT_LLM_SOURCE=nvidia)",
            details={"source": "huggingface", "model": settings.model},
        )
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    provider = settings.provider if settings.provider not in (None, "", "auto") else None
    # The published stub requires the legacy `model` alias instead of `repo_id`.
    endpoint = HuggingFaceEndpoint(  # type: ignore[call-arg]
        repo_id=settings.model,
        task="text-generation",
        provider=provider,
        max_new_tokens=settings.max_tokens,
        temperature=settings.temperature,
        timeout=int(settings.timeout),
        huggingfacehub_api_token=settings.api_key,
    )
    return ChatHuggingFace(llm=endpoint)


def _nvidia_model(settings: config.NvidiaConfig) -> Any:
    if not settings.api_key:
        raise LLMNotConfiguredError(
            "no NVIDIA key is configured: set NVIDIA_API_KEY "
            "(or select NEURALPILOT_LLM_SOURCE=huggingface)",
            details={"source": "nvidia", "model": settings.model},
        )
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    options: dict[str, Any] = {
        "model": settings.model,
        "api_key": settings.api_key,
        "temperature": settings.temperature,
        "max_completion_tokens": settings.max_tokens,
        "timeout": settings.timeout,
    }
    if settings.base_url:
        options["base_url"] = settings.base_url
    return ChatNVIDIA(**options)


def chat_model() -> Any:
    """The process-wide chat model, built once and reused across agent calls."""
    global _MODEL
    if _MODEL is None:
        _MODEL = build_chat_model()
    return _MODEL


def reset_chat_model() -> None:
    """Forget the cached model (tests, or after changing provider settings)."""
    global _MODEL
    _MODEL = None


# --- Structured call ------------------------------------------------------------


def call_structured[T: BaseModel](
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    model: Any | None = None,
) -> T:
    """Ask a model for one structured reply and return it validated.

    ``model`` is only for tests and for one model shared across calls; the
    default is the cached chat model for the selected provider.
    """
    active = model if model is not None else chat_model()
    method = structured_method()
    trace = _trace_config(metadata)
    messages = _messages(system, prompt)
    strict = config.LLM_STRUCTURED_OUTPUT.strip().lower() == "on"

    if method != "none":
        try:
            result = _provider_structured(active, schema, method, messages, trace)
            return _coerce(schema, result)
        except (LLMTransportError, LLMNotConfiguredError):
            raise
        except Exception as exc:  # noqa: BLE001 - any provider or parse failure
            if strict:
                raise LLMJSONError(
                    f"the model's structured output could not be validated: {exc}",
                    details={"source": config.LLM_SOURCE, "method": method},
                ) from exc
            logger.warning(
                "structured output via %s failed (%s); using the JSON-repair loop",
                method,
                exc,
            )
    return _json_loop(active, schema, prompt, system, trace)


def _provider_structured[T: BaseModel](
    model: Any, schema: type[T], method: str, messages: list[BaseMessage], trace: Any
) -> Any:
    # Tool calling takes an OpenAI tool / JSON schema, not a Pydantic class.
    schema_arg = schema.model_json_schema() if method == "function_calling" else schema
    runnable = model.with_structured_output(schema_arg, method=method)
    return _invoke(runnable, messages, trace, operation="structured")


def _parsed[T: BaseModel](schema: type[T], payload: Mapping[str, Any]) -> T:
    return schema.model_validate(dict(payload))


def _coerce[T: BaseModel](schema: type[T], result: Any) -> T:
    if isinstance(result, schema):
        return result
    if isinstance(result, BaseModel):
        result = result.model_dump()
    if isinstance(result, str):
        payload, error = _extract_json(result)
        if payload is None:
            raise ValueError(error)
        return _parsed(schema, payload)
    if isinstance(result, Mapping):
        return _parsed(schema, result)
    return schema.model_validate(result)


def _json_loop[T: BaseModel](
    model: Any, schema: type[T], prompt: str, system: str | None, trace: Any
) -> T:
    json_system = (system + "\n\n" if system else "") + (
        "Reply with one JSON object and nothing else. "
        "It must match this JSON Schema:\n"
        + json.dumps(schema.model_json_schema(), sort_keys=True)
    )
    repair = ""
    last_error = ""
    for attempt in range(1, JSON_REPAIR_ATTEMPTS + 1):
        message = _invoke(
            model,
            _messages(json_system, prompt + repair),
            trace,
            operation="json",
        )
        payload, error = _extract_json(_message_text(message))
        if payload is not None:
            try:
                return _parsed(schema, payload)
            except ValidationError as exc:
                error = _validation_text(exc)
        last_error = error or "the reply contained no JSON object"
        repair = "\n\n" + _repair_instruction(last_error)
        logger.warning(
            "JSON output attempt %d/%d failed: %s", attempt, JSON_REPAIR_ATTEMPTS, last_error
        )
    raise LLMJSONError(
        f"the model's JSON could not be validated after {JSON_REPAIR_ATTEMPTS} "
        f"attempt(s): {last_error}",
        details={"source": config.LLM_SOURCE},
    )


# --- Transport -------------------------------------------------------------------


def _invoke(target: Any, messages: list[BaseMessage], trace: Any, *, operation: str) -> Any:
    attempts = max(1, int(config.LLM_TRANSPORT_RETRIES))
    for attempt in range(1, attempts + 1):
        try:
            if trace is None:
                return target.invoke(messages)
            return target.invoke(messages, config=trace)
        except Exception as exc:  # noqa: BLE001 - provider/transport failure
            if attempt >= attempts:
                raise LLMTransportError(
                    f"the LLM provider failed after {attempts} attempt(s): {exc}",
                    details={
                        "operation": operation,
                        "source": config.LLM_SOURCE,
                        "attempts": attempts,
                    },
                ) from exc
            delay = min(
                config.LLM_BACKOFF_BASE_S * (2 ** (attempt - 1)),
                config.LLM_BACKOFF_MAX_S,
            )
            logger.warning(
                "LLM %s failed (attempt %d/%d): %s; retrying in %.1fs",
                operation,
                attempt,
                attempts,
                exc,
                delay,
            )
            time.sleep(delay)
    raise AssertionError("unreachable: the retry loop always returns or raises")


# --- Messages and JSON ------------------------------------------------------------


def _messages(system: str | None, prompt: str) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
    return messages


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def _extract_json(text: str) -> tuple[dict[str, Any] | None, str | None]:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value, None
    return None, "the reply contained no JSON object"


def _validation_text(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", ())) or "<root>"
        parts.append(f"{location}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts) or "the reply did not match the schema"


def _repair_instruction(error: str) -> str:
    return (
        "Your previous reply was not valid JSON for the required schema.\n"
        f"Error: {error}\n"
        "Reply again with one JSON object only: no prose, no Markdown, and every "
        "required field present with a valid value."
    )


# --- Tracing ----------------------------------------------------------------------


def _trace_config(metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The run name, tags and ids LangChain sends to LangSmith, or None.

    Only primitive metadata is forwarded, and the prompt is never included, so a
    trace can never carry a dataset row or an agent's full instruction.
    """
    if not config.LANGSMITH_TRACING:
        return None
    values = dict(metadata or {})
    clean = {
        str(key): value
        for key, value in values.items()
        if str(key) != "prompt" and isinstance(value, (str, int, float, bool))
    }
    agent = values.get("agent")
    run_name = f"neuralpilot.{agent}" if isinstance(agent, str) and agent else "neuralpilot.agent"
    return {
        "run_name": run_name,
        "tags": ["neuralpilot", config.LLM_SOURCE],
        "metadata": {
            "project": config.LANGSMITH_PROJECT,
            "source": config.LLM_SOURCE,
            "model": config.active_llm_model(),
            **clean,
        },
    }
