# agent-playbook-cache

A small, offline comparison of three ways a support agent can answer the same question when the underlying facts change between asks:

| Setup | What is reused across similar questions | Model calls on a repeat | Freshness |
| --- | --- | --- | --- |
| **Plain agent** | nothing — plans, calls tools, writes the reply every time | 2 | always current |
| **Semantic cache** | the *answer* — a stored reply for a similar earlier question about the same order | 0 | only as fresh as the cached moment |
| **Playbook agent** | the *procedure* — the tool steps and reply shape the planner chose | 1 | always current (steps re-run on live data) |

In production, support agents receive the same intent in many phrasings ("What's the status of my refund?", "Has my refund gone through yet?"). A semantic cache matches those paraphrases and returns the stored response, which is fine when the answer is static. Refund status is not static. The cached reply can still say *processing* after the money has gone out, and nothing downstream notices because the cache returned a perfectly well-formed answer. A plain agent avoids that by running the full reasoning loop on every request, which is right but spends a planning call re-deriving the same steps each time.

The playbook agent sits between the two. An **intent router** recognises a repeat of a known intent, pulls the stored **playbook** for it — not an answer, but the steps to produce one ("look up the order, check the refund status, reply using this template") — rebinds the entities in those steps to the new question, executes them against the live backend, and spends one model call rendering the reply. The semantic cache reuses the answer; the playbook reuses the steps, so the answer is always computed on live data.

This project is an independent, dependency-free implementation of that pattern. The same idea ships commercially as [Redis Iris](https://redis.io/iris); nothing here calls it.

## Run

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt      # pytest only; the demo itself is standard library
python -m pytest -q
python -m playbookcache              # the two-turn refund scenario, simulated model
python -m playbookcache --json       # same, machine-readable
python -m playbookcache --realtime --latency 2   # actually wait the virtual latency
```

The simulated model charges an illustrative fixed virtual latency per call (default 4.5 s) so the table shows call counts and assumed time without a network. These are not measured provider latencies. To run against a real model, set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `OPENAI_MODEL`) and pass `--openai`; the adapter uses only the standard library and the same two prompts. The base URL requires HTTPS (HTTP is allowed on loopback for local servers); redirects are refused and invalid plans fail explicitly. Never commit the key; the code reads it from the environment only.

### What the scenario shows

Turn 1 asks about a refund that is **processing**. The backend is then updated to **refunded**, and turn 2 asks the same thing in different words.

```
Question 1 (true status: processing): What's the status of my refund for order 1001?
  agent            cache LLM calls    time  ok  reply
  plain agent      n/a           2    9.0s  yes Your refund for order 1001 is currently processing. ...
  semantic cache   miss          2    9.5s  yes Your refund for order 1001 is currently processing. ...
  playbook agent   miss          2    9.5s  yes Your refund for order 1001 is currently processing. ...

Question 2 (true status: refunded): Has my refund for order 1001 gone through yet?
  agent            cache LLM calls    time  ok  reply
  plain agent      n/a           2    9.0s  yes Your refund for order 1001 is currently refunded. ...
  semantic cache   hit           0    0.5s  NO  Your refund for order 1001 is currently processing. ...
  playbook agent   hit           1    5.0s  yes Your refund for order 1001 is currently refunded. ...

Totals
  plain agent      4 LLM calls, 18.0s, 2/2 correct
  semantic cache   2 LLM calls, 10.0s, 1/2 correct
  playbook agent   3 LLM calls, 14.5s, 2/2 correct
```

The semantic cache is the fastest and the only one that is wrong. The playbook agent skips the planning call on the repeat, so it runs in about half the plain agent's time while still fetching the live status. The per-turn `tools:` line in the real output shows exactly which setup touched live data on each turn.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> E[embed + extract order id]
    E --> R{Intent router<br/>cosine ≥ threshold?}
    R -- miss --> P[LLM call 1: plan<br/>which tools, reply template]
    P --> S[(Playbook store<br/>intent vector + steps)]
    R -- hit --> S
    S --> B[rebind entities<br/>to this question]
    B --> T[Tools: lookup_order,<br/>get_refund_status]
    P --> T
    T --> L[(OrderStore<br/>live, mutable)]
    T --> A[LLM call 2: render reply<br/>from live tool results]
    A --> OUT[Reply]

    subgraph for comparison
        SC[Semantic cache:<br/>same router, but stores and<br/>returns the reply text itself] -. hit: 0 calls, 0 tools, stale .-> OUT
        PA[Plain agent:<br/>no router; plan + answer every time] -. 2 calls, always live .-> OUT
    end
```

Three agents share one base loop (`PlainAgent`). `SemanticCacheAgent` wraps it with a (question → reply) cache keyed on embedding similarity **and order id**, so a reply for one order cannot be returned for another. `PlaybookAgent` wraps it with a (question → plan) cache keyed by similarity, and on a hit rebinds every tool argument to the current order id and supplies the saved reply template to the rendering call. A question without an order id never replays or stores a playbook. Each agent in a run gets its own copy of the backend so the three never share state.

## Code map

| File | Responsibility |
| --- | --- |
| `playbookcache/backend.py` | `OrderStore` (the mutable system of record, with a demo dataset) and `Tools` (the typed, logged tool surface: `lookup_order`, `get_refund_status`). |
| `playbookcache/embeddings.py` | Deterministic hashed bag-of-words embedder with light synonym/stop-word normalisation, cosine similarity, and order-id extraction. Swap for a real embedding model via the `Embedder` protocol. |
| `playbookcache/llm.py` | `SimulatedLLM` (deterministic plan + answer with virtual latency and call accounting) and `OpenAIChatLLM` (same two prompts against an OpenAI-compatible endpoint, key from the environment). |
| `playbookcache/agents.py` | `PlainAgent`, `SemanticCacheAgent`, `PlaybookAgent` and the `Turn` record (reply, LLM calls, seconds, tool calls, hit/miss, notes). |
| `playbookcache/scenario.py` | The two-turn refund script, per-agent isolated runs, the correctness judge, and the text report. |
| `playbookcache/cli.py`, `__main__.py` | `python -m playbookcache` with `--latency`, `--realtime`, `--openai`, `--json`. |
| `playbookcache/__init__.py` | Exposes the agent, backend, model and scenario APIs. |
| `tests/test_agents.py` | Agent behavior, entity boundaries, saved reply templates and CLI output. |
| `tests/test_http_adapter.py` | Mocked HTTP request/response contracts, invalid plans, bounded bodies, safe errors and refused redirects; makes no provider calls. |

## Limits and extension points

The embedder is a toy chosen so the whole thing runs in milliseconds with no downloads; in a real system use a sentence-embedding model and tune the threshold on labelled paraphrase pairs, because every design here inherits the router's false-positive rate. Playbooks store tool steps and a reply template, not model weights or reasoning traces; invalidation is by intent, and a playbook should be dropped when the tool set or policy changes. The simulated planner is rule-based so results are reproducible; the `--openai` path exercises the same control flow with a live model, where latencies and wording will vary.

## Related projects

- [Redis Iris](https://redis.io/iris) — a production real-time context engine built around the intent-router-plus-playbook idea that this demo reimplements in miniature.
- [GPTCache](https://github.com/zilliztech/GPTCache) — an open-source semantic cache; the "reuse the answer" design in the comparison.
