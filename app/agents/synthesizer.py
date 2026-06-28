from __future__ import annotations

import json
from typing import List

from app.json_utils import parse_json_response
from app.llm_client import LLMClient
from app.schemas.models import Critique, FinalReport, ResearchResult

SYSTEM_PROMPT = """You are a synthesis agent. You will be given the original research \
question, a set of structured findings, and a critique of those findings. Produce a \
final report that integrates the findings into a coherent summary, surfaces the most \
important points as key findings, and lists any unresolved questions raised by the \
critique.

Respond ONLY with valid JSON matching this shape:
{
  "summary": "...",
  "key_findings": [{"claim": "...", "source": null, "confidence": 0.0-1.0}, ...],
  "unresolved_questions": ["...", ...]
}
"""


class SynthesizerAgent:
    """Combines the research findings and the critic's review into the
    final report."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def synthesize(
        self, query: str, results: List[ResearchResult], critique: Critique
    ) -> FinalReport:
        payload = json.dumps(
            {
                "query": query,
                "results": [r.model_dump() for r in results],
                "critique": critique.model_dump(),
            }
        )
        raw = self.llm.complete(system=SYSTEM_PROMPT, user=payload, max_tokens=3072)
        data = parse_json_response(raw)
        return FinalReport(
            query=query,
            summary=data["summary"],
            key_findings=data["key_findings"],
            unresolved_questions=data.get("unresolved_questions", []),
        )
