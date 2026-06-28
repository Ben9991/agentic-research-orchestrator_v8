# Agentic Research Orchestrator

A small multi-agent system that plans, researches, critiques, and synthesizes
answers to a research question — built to demonstrate agentic orchestration
patterns (planning, parallel task execution, real tool use, tiered model
selection, and a full audit trail) as a production service, not a notebook.

## Architecture

```
                     ┌────────────┐
   query  ─────────► │  Planner   │  (haiku)
                     └─────┬──────┘
                           │ sub-tasks
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │Researcher│ │Researcher│ │Researcher│   (haiku, run concurrently,
        │+ web     │ │+ web     │ │+ web     │    real web search per task)
        │  search  │ │  search  │ │  search  │
        └────┬─────┘ └────┬─────┘ └────┬─────┘
             └────────────┼────────────┘
                           ▼
                    ┌────────────┐
                    │   Critic   │  (sonnet) ← governance/evaluation checkpoint
                    └─────┬──────┘
                           ▼
                    ┌────────────┐
                    │Synthesizer │  (sonnet)
                    └─────┬──────┘
                           ▼
                     FinalReport
                  (+ full TraceEvent log)
```

**Planner** — decomposes a research question into 2–4 independently
researchable sub-tasks.

**Researcher** (one per sub-task, run concurrently) — uses Claude's web
search tool to find current information and returns structured `Finding`s
with source URLs and explicit confidence scores. Search is server-executed
by the Anthropic API within a single request — no client-side tool loop
needed.

**Critic** — reviews all findings together for contradictions, low-confidence
claims, and gaps before synthesis is allowed to proceed. This is the
governance checkpoint: the pipeline halts rather than synthesizing a
misleading report if it finds high-severity issues.

**Synthesizer** — produces the final structured report, including any
unresolved questions the critic raised.

**Orchestrator** — coordinates the above, runs research sub-tasks
concurrently via a thread pool, retries failed research calls, and records
every step to a `TraceEvent` log independent of the final report.

## Model tiering

Not every step needs the same model (see `app/config.py`):

| Agent | Model | Why |
|---|---|---|
| Planner | Haiku | Straightforward decomposition |
| Researcher | Haiku | Runs N times in parallel; web search does the heavy lifting |
| Critic | Sonnet | Judgment-heavy — spotting contradictions/gaps |
| Synthesizer | Sonnet | Needs to produce coherent, well-written prose |

This is a real cost/latency lever in production agentic systems: the
research fan-out is the part of the pipeline that runs most often (once per
sub-task), so keeping it on a fast/cheap model while reserving the stronger
model for the two single-shot judgment steps materially affects both cost
and end-to-end latency.

## Concurrency

Research sub-tasks are independent of each other, so the orchestrator runs
them concurrently using a thread pool rather than a sequential loop — see
`Orchestrator.run` in `app/orchestrator.py`. Since each task is a
network-bound LLM call (mostly waiting on the API, not on CPU), this is a
case where Python threads parallelize effectively despite the GIL.

## Why structured I/O between agents

Every agent communicates through typed Pydantic models (`app/schemas/models.py`),
not free-text. This makes each agent's output independently validatable and
testable, and it's what lets the orchestrator detect a malformed response
before it propagates downstream rather than failing silently three steps later.

## Running locally

```bash
$env:ANTHROPIC_API_KEY = "your-key-here"     # PowerShell
# or: export ANTHROPIC_API_KEY=your-key-here  # Mac/Linux
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then visit `http://127.0.0.1:8000/docs` for an interactive UI, or call it directly:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the tradeoffs of agentic AI in regulated industries?"}'
```

```powershell
# PowerShell
$body = @{ query = "What are the tradeoffs of agentic AI in regulated industries?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/research" -Method Post -Body $body -ContentType "application/json"
```

```bash
# Python (see scripts/call_api.py for a runnable version)
python -c "
import requests
r = requests.post('http://127.0.0.1:8000/research', json={'query': 'your question'})
print(r.json())
"
```

## Running with Docker

```bash
docker build -t agentic-research-orchestrator .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your-key-here agentic-research-orchestrator
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v       # unit + integration tests, no API key needed (LLM calls are mocked)
ruff check .    # lint
```

All agent and orchestrator tests run against fake LLM clients (see
`tests/conftest.py` and `tests/test_orchestrator_integration.py`) that
return scripted JSON responses — this keeps the suite fast, free, and
deterministic. The integration tests route responses by matching content in
the prompt rather than by call order, since research calls now happen
concurrently across threads and have no guaranteed ordering.

## Design tradeoffs / what's intentionally simple

- Retry logic is a simple fixed-count retry on the Researcher; a production
  version would add exponential backoff and dead-letter handling for
  persistent failures.
- The thread pool sizes itself to the number of sub-tasks; a production
  version under real load would want a bounded pool shared across requests
  rather than one pool per request.
- The trace log lives only in memory for the duration of a request; a
  production version would persist it (file, database) for later audit,
  which is the actual mechanic behind "AI governance" in a real deployment.
