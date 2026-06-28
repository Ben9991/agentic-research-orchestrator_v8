"""
LLMs asked to "respond only with JSON" don't always comply perfectly, so this
strips out any markdown code fence (```json ... ```) or stray sentences
wrapped around the JSON before parsing it, instead of trusting every agent's
prompt to be followed exactly.
"""
from __future__ import annotations

import json
import re
from typing import Any


def parse_json_response(raw: str) -> Any:
    """Pulls a JSON object or array out of a raw LLM response, even if it's
    wrapped in a markdown code fence or has extra text around it."""
    text = raw.strip()

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    brace_match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(1))

    raise json.JSONDecodeError(f"Could not extract JSON from response: {raw!r}", text, 0)
