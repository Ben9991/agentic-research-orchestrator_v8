from app.agents.researcher import ResearchAgent
from app.schemas.models import SubTask, TaskStatus


def test_researcher_returns_findings(make_fake_llm):
    llm = make_fake_llm(
        [{"findings": [{"claim": "X is true", "source": None, "confidence": 0.8}]}]
    )
    agent = ResearchAgent(llm)
    task = SubTask(id="task-1", question="Is X true?", rationale="core question")

    result = agent.research(task)

    assert result.task_id == "task-1"
    assert result.status == TaskStatus.COMPLETE
    assert len(result.findings) == 1
    assert result.findings[0].confidence == 0.8


def test_researcher_handles_malformed_response_gracefully(make_fake_llm):
    """Malformed JSON from the LLM should result in status=FAILED, not a
    raised exception."""
    llm = make_fake_llm([{}])  # missing "findings" key
    agent = ResearchAgent(llm)
    task = SubTask(id="task-2", question="Is Y true?", rationale="core question")

    result = agent.research(task)

    assert result.status == TaskStatus.FAILED
    assert result.findings == []
