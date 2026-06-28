"""Wrapper around the Anthropic API that all four agents call through."""
from __future__ import annotations

import os
from typing import Any

import anthropic

WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}


class LLMClient:
    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Export it before running the service."
                )
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 2048,
        tools: list[dict] | None = None,
    ) -> str:
        """Sends a single prompt to Claude and returns the text response.
        Pass `tools` to enable tool use, e.g. web search."""
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if tools:
            kwargs["tools"] = tools

        response = self.client.messages.create(**kwargs)

        if response.stop_reason == "max_tokens":
            raise RuntimeError(
                f"LLM response was truncated at max_tokens={max_tokens}. "
                "Increase max_tokens or shorten the expected output."
            )

        return "".join(block.text for block in response.content if block.type == "text")
