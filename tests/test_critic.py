from app.agents.critic import CriticAgent
from app.schemas.models import Finding, ResearchResult, TaskStatus


def test_critic_approves_clean_findings(make_fake_llm):
    llm = make_fake_llm([{"issues": [], "approved": True}])
    agent = CriticAgent(llm)
    results = [
        ResearchResult(
            task_id="task-1",
            findings=[Finding(claim="X is true", source=None, confidence=0.9)],
            status=TaskStatus.COMPLETE,
        )
    ]

    critique = agent.critique(results)

    assert critique.approved is True
    assert critique.issues == []


def test_critic_flags_high_severity_issue(make_fake_llm):
    llm = make_fake_llm(
        [
            {
                "issues": [
                    {"task_id": "task-1", "issue": "Claim contradicts task-2 finding", "severity": "high"}
                ],
                "approved": False,
            }
        ]
    )
    agent = CriticAgent(llm)
    results = [
        ResearchResult(
            task_id="task-1",
            findings=[Finding(claim="X is true", source=None, confidence=0.3)],
            status=TaskStatus.COMPLETE,
        )
    ]

    critique = agent.critique(results)

    assert critique.approved is False
    assert critique.issues[0].severity == "high"
