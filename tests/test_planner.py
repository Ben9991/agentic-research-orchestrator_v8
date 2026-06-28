from app.agents.planner import PlannerAgent


def test_planner_produces_subtasks(make_fake_llm):
    llm = make_fake_llm(
        [
            {
                "sub_tasks": [
                    {"id": "task-1", "question": "What is X?", "rationale": "Establishes baseline"},
                    {"id": "task-2", "question": "How does X compare to Y?", "rationale": "Adds context"},
                ]
            }
        ]
    )
    agent = PlannerAgent(llm)

    plan = agent.plan("Tell me about X")

    assert plan.original_query == "Tell me about X"
    assert len(plan.sub_tasks) == 2
    assert plan.sub_tasks[0].id == "task-1"
    assert llm.calls[0][1] == "Tell me about X"
