from __future__ import annotations

from app.json_utils import parse_json_response
from app.llm_client import LLMClient
from app.schemas.models import ResearchPlan, SubTask

SYSTEM_PROMPT = """You are a research planning agent. Given a research question, \
break it into 2-4 focused sub-tasks that, together, would let someone answer the \
original question thoroughly. Each sub-task should be independently researchable.

Respond ONLY with valid JSON matching this shape:
{
  "sub_tasks": [
    {"id": "task-1", "question": "...", "rationale": "..."},
    ...
  ]
}
"""


class PlannerAgent:
    """Breaks a research query into a small set of independent sub-tasks."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def plan(self, query: str) -> ResearchPlan:
        raw = self.llm.complete(system=SYSTEM_PROMPT, user=query)
        data = parse_json_response(raw)
        sub_tasks = [SubTask(**t) for t in data["sub_tasks"]]
        return ResearchPlan(original_query=query, sub_tasks=sub_tasks)
