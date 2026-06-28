"""Pydantic models for the data passed between agents: the planner's task
list, a researcher's findings, the critic's review, and the final report."""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETE = "complete"
    FAILED = "failed"


class SubTask(BaseModel):
    """One sub-question produced by the planner."""

    id: str = Field(..., description="Unique identifier, e.g. 'task-1'")
    question: str = Field(..., description="The specific question this sub-task must answer")
    rationale: str = Field(..., description="Why the planner believes this sub-task matters")


class ResearchPlan(BaseModel):
    """The planner's output: the original query plus its sub-tasks."""

    original_query: str
    sub_tasks: List[SubTask]


class Finding(BaseModel):
    """A single claim from a research agent, with source and confidence."""

    claim: str
    source: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)


class ResearchResult(BaseModel):
    """A research agent's output for one sub-task."""

    task_id: str
    findings: List[Finding]
    status: TaskStatus


class CritiqueIssue(BaseModel):
    """A single gap, contradiction, or weak claim flagged by the critic."""

    task_id: str
    issue: str
    severity: str = Field(..., description="'low' | 'medium' | 'high'")


class Critique(BaseModel):
    """The critic's review of all research findings, plus its verdict on
    whether they're ready for synthesis."""

    issues: List[CritiqueIssue]
    approved: bool = Field(
        ..., description="True if findings are sufficient to synthesize a final report"
    )


class FinalReport(BaseModel):
    """The synthesizer's output, returned to the caller."""

    query: str
    summary: str
    key_findings: List[Finding]
    unresolved_questions: List[str] = Field(default_factory=list)


class TraceEvent(BaseModel):
    """One entry in the run's step-by-step log."""

    step: str
    agent: str
    detail: str
    timestamp: str
