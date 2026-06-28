from app.config import MODEL_CONFIG
 
 
def test_all_agents_have_a_model_assigned():
    expected_agents = {"planner", "researcher", "critic", "synthesizer"}
    assert expected_agents.issubset(MODEL_CONFIG.keys())
    for agent, model in MODEL_CONFIG.items():
        assert isinstance(model, str) and model, f"{agent} has no model configured"