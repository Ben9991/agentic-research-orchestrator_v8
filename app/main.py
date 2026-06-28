from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.orchestrator import Orchestrator, OrchestrationError
from app.schemas.models import FinalReport, TraceEvent

app = FastAPI(
    title="Agentic Research Orchestrator",
    description=(
        "A multi-agent system that plans, researches, critiques, and synthesizes "
        "answers to a research question, with a full decision trace for auditability."
    ),
    version="0.1.0",
)


class ResearchRequest(BaseModel):
    query: str


class ResearchResponse(BaseModel):
    report: FinalReport
    trace: list[TraceEvent]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    orchestrator = Orchestrator()
    try:
        report = orchestrator.run(request.query)
    except OrchestrationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ResearchResponse(report=report, trace=orchestrator.trace)
