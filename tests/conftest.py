from __future__ import annotations

import json
from typing import Callable

import pytest

from app.llm_client import LLMClient


class FakeLLMClient(LLMClient):
    """Drop-in replacement for LLMClient that returns scripted responses
    instead of calling the Anthropic API. `responses` is a queue of JSON
    strings returned in order on successive `.complete()` calls."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, max_tokens: int = 2048, tools=None) -> str:
        self.calls.append((system, user))
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return self._responses.pop(0)


@pytest.fixture
def make_fake_llm() -> Callable[[list[dict]], FakeLLMClient]:
    """Factory fixture: pass a list of dicts, get back a FakeLLMClient that
    yields them as JSON strings in order."""

    def _make(payloads: list[dict]) -> FakeLLMClient:
        return FakeLLMClient([json.dumps(p) for p in payloads])

    return _make
