"""The two-turn refund scenario that separates the three designs.

Turn 1 asks about a refund while it is *processing*. The state then changes
to *refunded*, and turn 2 asks the same thing in different words. A correct
reply must mention the current status.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .agents import PlainAgent, PlaybookAgent, SemanticCacheAgent, Turn
from .backend import OrderStore, Tools
from .llm import SimulatedLLM


@dataclass
class Step:
    question: str
    expected_status: str
    mutate: Callable[[OrderStore], None] | None = None  # applied before the question is asked


DEFAULT_SCRIPT = [
    Step("What's the status of my refund for order 1001?", "processing"),
    Step("Has my refund for order 1001 gone through yet?", "refunded",
         mutate=lambda s: s.set_refund_status("1001", "refunded")),
]


@dataclass
class Result:
    agent: str
    turns: list[Turn] = field(default_factory=list)
    correct: list[bool] = field(default_factory=list)

    @property
    def total_calls(self) -> int:
        return sum(t.llm_calls for t in self.turns)

    @property
    def total_seconds(self) -> float:
        return sum(t.seconds for t in self.turns)


def judge(reply: str, expected_status: str) -> bool:
    return expected_status.lower() in reply.lower()


def make_agents(llm_factory: Callable[[], SimulatedLLM], store_factory: Callable[[], OrderStore]):
    """Each agent gets its own store copy and model so runs do not share state."""
    agents = []
    for cls in (PlainAgent, SemanticCacheAgent, PlaybookAgent):
        store = store_factory()
        agents.append((cls(llm_factory(), Tools(store)), store))
    return agents


def run(script: list[Step] = DEFAULT_SCRIPT, latency: float = 4.5, realtime: bool = False,
        llm_factory: Callable[[], SimulatedLLM] | None = None) -> list[Result]:
    llm_factory = llm_factory or (lambda: SimulatedLLM(latency=latency, realtime=realtime))
    results = []
    for agent, store in make_agents(llm_factory, OrderStore.demo):
        res = Result(agent.name)
        for step in script:
            if step.mutate:
                step.mutate(store)
            turn = agent.handle(step.question)
            res.turns.append(turn)
            res.correct.append(judge(turn.reply, step.expected_status))
        results.append(res)
    return results


def format_results(results: list[Result], script: list[Step] = DEFAULT_SCRIPT) -> str:
    lines = []
    for i, step in enumerate(script):
        lines.append(f"\nQuestion {i + 1} (true status: {step.expected_status}): {step.question}")
        lines.append(f"  {'agent':<16} {'cache':<5} {'LLM calls':>9} {'time':>7}  {'ok':<3} reply")
        for r in results:
            t = r.turns[i]
            lines.append(
                f"  {r.agent:<16} {t.cache:<5} {t.llm_calls:>9} {t.seconds:>6.1f}s  {'yes' if r.correct[i] else 'NO ':<3} {t.reply}"
            )
            lines.append(f"  {'':<16} tools: {', '.join(t.tool_calls) or '-'}; {t.notes}")
    lines.append("\nTotals")
    for r in results:
        lines.append(
            f"  {r.agent:<16} {r.total_calls} LLM calls, {r.total_seconds:.1f}s, "
            f"{sum(r.correct)}/{len(r.correct)} correct"
        )
    return "\n".join(lines)
