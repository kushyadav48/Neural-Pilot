"""Deterministic stand-ins for the agents' LLM transport.

No test in this directory needs a token, a provider or the network: each agent
accepts a `StructuredCaller`, and `FakeCaller` answers from a queue of replies.
"""

from __future__ import annotations

import pytest

__all__ = ["FakeCaller"]


class FakeCaller:
    """A `StructuredCaller` that answers from a queue and records its prompts."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str | None] = []
        self.metadata: list[dict] = []

    def __call__(self, prompt, schema, *, system=None, metadata=None):
        self.prompts.append(prompt)
        self.systems.append(system)
        self.metadata.append(dict(metadata or {}))
        if not self.replies:
            raise AssertionError("unexpected LLM call: no reply is queued")
        reply = self.replies.pop(0)
        return reply if isinstance(reply, schema) else schema.model_validate(reply)


@pytest.fixture
def fake_caller():
    """Build a `FakeCaller` with one queued reply per agent call."""

    def build(*replies) -> FakeCaller:
        return FakeCaller(*replies)

    return build
