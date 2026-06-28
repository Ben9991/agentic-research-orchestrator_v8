from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import List

from app.agents.critic import CriticAgent
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearchAgent
from app.agents.synthesizer import SynthesizerAgent
from app.config import MODEL_CONFIG
from app.llm_client import LLMClient
from app.schemas.models import FinalReport, ResearchResult, SubTask, TaskStatus, TraceEvent

MAX_RESEARCH_RETRIES = 1


class OrchestrationError(Exception):
    """Raised when the pipeline cannot produce a report after retries."""


class Orchestrator:
    """Runs the pipeline: plan -> parallel research -> critique -> synthesis.
    Logs each step to `self.trace`."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        if llm is not None:
            planner_llm = researcher_llm = critic_llm = synthesizer_llm = llm
        else:
            planner_llm = LLMClient(model=MODEL_CONFIG["planner"])
            researcher_llm = LLMClient(model=MODEL_CONFIG["researcher"])
            critic_llm = LLMClient(model=MODEL_CONFIG["critic"])
            synthesizer_llm = LLMClient(model=MODEL_CONFIG["synthesizer"])

        self.planner = PlannerAgent(planner_llm)
        self.researcher = ResearchAgent(researcher_llm)
        self.critic = CriticAgent(critic_llm)
        self.synthesizer = SynthesizerAgent(synthesizer_llm)
        self.trace: List[TraceEvent] = []

    def _log(self, step: str, agent: str, detail: str) -> None:
        self.trace.append(
            TraceEvent(
                step=step,
                agent=agent,
                detail=detail,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        )

    def _research_with_retry(self, task: SubTask) -> ResearchResult:
        """Runs one research sub-task, retrying once on failure."""
        self._log("research_start", "researcher", f"Researching {task.id}: {task.question!r}")
        result = self.researcher.research(task)

        retries = 0
        while result.status == TaskStatus.FAILED and retries < MAX_RESEARCH_RETRIES:
            retries += 1
            self._log("research_retry", "researcher", f"Retrying {task.id} (attempt {retries})")
            result = self.researcher.research(task)

        if result.status == TaskStatus.FAILED:
            self._log("research_failed", "researcher", f"{task.id} failed after retries")
        else:
            self._log(
                "research_complete",
                "researcher",
                f"{task.id} produced {len(result.findings)} findings",
            )
        return result

    def run(self, query: str) -> FinalReport:
        self.trace = []

        self._log("plan_start", "planner", f"Decomposing query: {query!r}")
        plan = self.planner.plan(query)
        self._log(
            "plan_complete",
            "planner",
            f"Produced {len(plan.sub_tasks)} sub-tasks: {[t.id for t in plan.sub_tasks]}",
        )

        # All the sub-tasks get researched at the same time in a thread pool
        # instead of one after another.
        results: List[ResearchResult] = [None] * len(plan.sub_tasks)  # type: ignore[list-item]
        with ThreadPoolExecutor(max_workers=max(len(plan.sub_tasks), 1)) as executor:
            future_to_index = {
                executor.submit(self._research_with_retry, task): i
                for i, task in enumerate(plan.sub_tasks)
            }
            for future in as_completed(future_to_index):
                results[future_to_index[future]] = future.result()

        if all(r.status == TaskStatus.FAILED for r in results):
            self._log("orchestration_aborted", "orchestrator", "All research tasks failed")
            raise OrchestrationError("All research tasks failed; cannot synthesize a report.")

        self._log("critique_start", "critic", "Reviewing findings for gaps and contradictions")
        critique = self.critic.critique(results)
        self._log(
            "critique_complete",
            "critic",
            f"approved={critique.approved}, issues={len(critique.issues)}",
        )

        self._log("synthesis_start", "synthesizer", "Producing final report")
        report = self.synthesizer.synthesize(query, results, critique)
        self._log("synthesis_complete", "synthesizer", "Final report produced")

        return report
