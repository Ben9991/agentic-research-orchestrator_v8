"""
Per-agent model configuration.
 
This will allow us to swap in different models for different agents against each agents contract requirements in order to optimize for cost, speed, and quality.
"""
 
MODEL_CONFIG = {
    "planner": "claude-haiku-4-5-20251001",  # straightforward decomposition
    "researcher": "claude-haiku-4-5-20251001",  # fast, runs N times in parallel; web search does the heavy lifting
    "critic": "claude-sonnet-4-6",  # judgment-heavy: spotting contradictions/gaps
    "synthesizer": "claude-sonnet-4-6",  # needs to produce coherent, well-written prose
}
 