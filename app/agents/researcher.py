from __future__ import annotations

import logging

from app.json_utils import parse_json_response
from app.llm_client import WEB_SEARCH_TOOL, LLMClient
from app.schemas.models import Finding, ResearchResult, SubTask, TaskStatus

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a research agent. You will be given one specific question.
Use the web_search tool to find current, relevant information, then answer the question
based on what you find. Be explicit about your confidence in each claim, and include the
source URL for any claim that came from a search result. Limit yourself to 3-5 findings,
each claim a single concise sentence.

After you are done searching, respond with ONLY valid JSON matching this shape (no other
text before or after the JSON):
{
  "findings": [
    {"claim": "...", "source": "https://... or null if not from a search result", "confidence": 0.0-1.0},
    ...
  ]
}
"""


class ResearchAgent:
    """Researches a single sub-task via web search and returns structured
    findings with confidence scores."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def research(self, task: SubTask) -> ResearchResult:
        try:
            raw = self.llm.complete(
                system=SYSTEM_PROMPT,
                user=task.question,
                max_tokens=3072,
                tools=[WEB_SEARCH_TOOL],
            )
            data = parse_json_response(raw)
            findings = [Finding(**f) for f in data["findings"]]
            return ResearchResult(task_id=task.id, findings=findings, status=TaskStatus.COMPLETE)
        except Exception:
            logger.exception("Research agent failed for task %s", task.id)
            return ResearchResult(task_id=task.id, findings=[], status=TaskStatus.FAILED)
