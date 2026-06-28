from __future__ import annotations

import json
from typing import List

from app.json_utils import parse_json_response
from app.llm_client import LLMClient
from app.schemas.models import Critique, CritiqueIssue, ResearchResult

SYSTEM_PROMPT = """You are a critic agent reviewing research findings before they are \
synthesized into a final report. Look for: low-confidence claims presented without \
caveats, contradictions between findings, and gaps relative to what the findings should \
cover. Be skeptical but fair.

Respond ONLY with valid JSON matching this shape:
{
  "issues": [
    {"task_id": "...", "issue": "...", "severity": "low|medium|high"},
    ...
  ],
  "approved": true|false
}

Set "approved" to false only if there are "high" severity issues that would make the \
final report misleading.
"""


class CriticAgent:
    """Reviews the research findings for gaps and contradictions and
    decides whether they're ready for synthesis."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def critique(self, results: List[ResearchResult]) -> Critique:
        payload = json.dumps([r.model_dump() for r in results])
        raw = self.llm.complete(system=SYSTEM_PROMPT, user=payload)
        data = parse_json_response(raw)
        issues = [CritiqueIssue(**i) for i in data["issues"]]
        return Critique(issues=issues, approved=data["approved"])
