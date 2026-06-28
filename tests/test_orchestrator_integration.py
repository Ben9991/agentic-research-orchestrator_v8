import json
import threading

from app.llm_client import LLMClient
from app.orchestrator import Orchestrator, OrchestrationError

class RoutedFakeLLMClient(LLMClient):
    """A FakeLLMClient that matches responses by substring in the `user`
    prompt rather than by call order, so it works correctly when research
    agents call it concurrently from multiple threads."""

    def __init__(self, routes: list[tuple[str, dict]], default: dict | None = None) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._routes = routes
        self._default = default
        self.calls: list[str] = []

    def complete(self, system: str, user: str, max_tokens: int = 2048, tools=None) -> str:
        with self._lock:
            self.calls.append(user)
            for marker, payload in self._routes:
                if marker in user:
                    return json.dumps(payload)
            if self._default is not None:
                return json.dumps(self._default)
            raise AssertionError(f"RoutedFakeLLMClient: no route matched user={user!r}")


def test_full_pipeline_happy_path():
    routes = [
        # Order matters: more specific markers must come first, since
        # shorter markers like the bare query text also appear inside
        # later payloads (e.g. synthesizer's payload includes "query").
        ("\"approved\"", {
            "summary": "X is A and Y is B.",
            "key_findings": [{"claim": "X is A", "source": None, "confidence": 0.9}],
            "unresolved_questions": [],
        }),
        ('"status": "complete"', {"issues": [], "approved": True}),
        ("What is X?", {"findings": [{"claim": "X is A", "source": None, "confidence": 0.9}]}),
        ("What is Y?", {"findings": [{"claim": "Y is B", "source": None, "confidence": 0.7}]}),
        ("Compare X and Y", {"sub_tasks": [
            {"id": "task-1", "question": "What is X?", "rationale": "baseline"},
            {"id": "task-2", "question": "What is Y?", "rationale": "comparison"},
        ]}),
    ]
    llm = RoutedFakeLLMClient(routes)
    orchestrator = Orchestrator(llm=llm)

    result = orchestrator.run("Compare X and Y")

    assert result.summary == "X is A and Y is B."
    step_names = [e.step for e in orchestrator.trace]
    assert "plan_complete" in step_names
    assert step_names.count("research_complete") == 2
    assert "critique_complete" in step_names
    assert "synthesis_complete" in step_names


def test_pipeline_retries_failed_research_then_succeeds():
    """First call for the research task returns malformed JSON; the retry
    succeeds."""
    call_count = {"research": 0}

    class FlakyThenSucceedsClient(LLMClient):
        def __init__(self):
            super().__init__()
            self._lock = threading.Lock()

        def complete(self, system, user, max_tokens=2048, tools=None):
            with self._lock:
                if user == "Tell me about X":
                    return json.dumps(
                        {"sub_tasks": [{"id": "task-1", "question": "What is X?", "rationale": "baseline"}]}
                    )
                if user == "What is X?":
                    call_count["research"] += 1
                    if call_count["research"] == 1:
                        return json.dumps({})  # malformed: missing "findings"
                    return json.dumps(
                        {"findings": [{"claim": "X is A", "source": None, "confidence": 0.6}]}
                    )
                if '"approved"' in user:
                    return json.dumps(
                        {"summary": "X is A.", "key_findings": [], "unresolved_questions": []}
                    )
                if '"status": "complete"' in user:
                    return json.dumps({"issues": [], "approved": True})
                raise AssertionError(f"no route for {user!r}")

    orchestrator = Orchestrator(llm=FlakyThenSucceedsClient())

    result = orchestrator.run("Tell me about X")

    assert result.summary == "X is A."
    step_names = [e.step for e in orchestrator.trace]
    assert "research_retry" in step_names


def test_pipeline_aborts_when_all_research_fails():
    class AlwaysFailsResearchClient(LLMClient):
        def __init__(self):
            super().__init__()
            self._lock = threading.Lock()

        def complete(self, system, user, max_tokens=2048, tools=None):
            with self._lock:
                if user == "Tell me about X":
                    return json.dumps(
                        {"sub_tasks": [{"id": "task-1", "question": "What is X?", "rationale": "baseline"}]}
                    )
                if user == "What is X?":
                    return json.dumps({})  # always malformed
                raise AssertionError(f"no route for {user!r}")

    orchestrator = Orchestrator(llm=AlwaysFailsResearchClient())

    try:
        orchestrator.run("Tell me about X")
        assert False, "expected OrchestrationError"
    except OrchestrationError:
        pass

    step_names = [e.step for e in orchestrator.trace]
    assert "orchestration_aborted" in step_names
