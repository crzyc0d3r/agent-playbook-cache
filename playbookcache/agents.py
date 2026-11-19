"""Three ways to answer the same support question.

* ``PlainAgent`` runs the full loop every time: one model call to plan which
  tools to use, the tool calls, one model call to write the reply. Always
  current, always two calls.
* ``SemanticCacheAgent`` embeds the question and, if a sufficiently similar
  question has been answered before, returns the **stored reply** with no
  model or tool calls. Fast, but the reply is only as fresh as the moment it
  was cached: when the underlying state changes (a refund that has since
  gone through) the cache keeps serving the old answer.
* ``PlaybookAgent`` also embeds the question, but what it stores and reuses
  is the **procedure**: the tool steps the planner chose and the shape of the
  reply. On a hit it skips the planning call, executes the stored steps
  against live data, and spends one model call rendering the reply. The
  answer is recomputed from current state every time; only the thinking
  about *how* to answer is reused.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .backend import Tools
from .embeddings import cosine, embed, extract_order_id
from .llm import SimulatedLLM


@dataclass
class Turn:
    agent: str
    question: str
    reply: str
    llm_calls: int
    seconds: float
    tool_calls: list[str]
    cache: str  # "miss" | "hit" | "n/a"
    notes: str = ""


class PlainAgent:
    name = "plain agent"

    def __init__(self, llm: SimulatedLLM, tools: Tools):
        self.llm, self.tools = llm, tools

    def _execute(self, steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for step in steps:
            results[step["tool"]] = self.tools.call(step["tool"], **step.get("args", {}))
        return results

    def handle(self, question: str) -> Turn:
        self.llm.stats.reset()
        before = len(self.tools.calls)
        plan = self.llm.plan(question, self.tools.names, extract_order_id(question))
        results = self._execute(plan["steps"])
        reply = self.llm.answer(question, results, plan["reply_template"])
        return Turn(
            self.name, question, reply, self.llm.stats.calls, self.llm.stats.seconds,
            [c[0] for c in self.tools.calls[before:]], "n/a", "planned + answered",
        )


@dataclass
class CacheEntry:
    question: str
    vector: list[float]
    reply: str
    order_id: str


class SemanticCacheAgent(PlainAgent):
    name = "semantic cache"

    def __init__(self, llm: SimulatedLLM, tools: Tools, threshold: float = 0.6, lookup_seconds: float = 0.5):
        super().__init__(llm, tools)
        self.threshold = threshold
        self.lookup_seconds = lookup_seconds
        self.entries: list[CacheEntry] = []

    def _nearest(self, vector: list[float], order_id: str | None) -> tuple[CacheEntry | None, float]:
        best, score = None, -1.0
        for e in self.entries:
            if e.order_id != order_id:
                continue
            s = cosine(vector, e.vector)
            if s > score:
                best, score = e, s
        return best, score

    def handle(self, question: str) -> Turn:
        vector = embed(question)
        order_id = extract_order_id(question)
        hit, score = self._nearest(vector, order_id)
        if hit is not None and score >= self.threshold:
            return Turn(self.name, question, hit.reply, 0, self.lookup_seconds, [], "hit",
                        f"similarity {score:.2f} to {hit.question!r}; stored reply returned unchanged")
        turn = super().handle(question)
        if order_id is not None:
            self.entries.append(CacheEntry(question, vector, turn.reply, order_id))
        turn.agent, turn.cache = self.name, "miss"
        turn.seconds += self.lookup_seconds
        turn.notes = "miss: planned + answered" + (", reply stored for this order" if order_id else "; no order id to cache")
        return turn


@dataclass
class Playbook:
    intent: str
    vector: list[float]
    steps: list[dict[str, Any]]
    reply_template: str
    uses: int = 0


class PlaybookAgent(PlainAgent):
    """Intent router + stored procedures; answers are always computed from live data."""

    name = "playbook agent"

    def __init__(self, llm: SimulatedLLM, tools: Tools, threshold: float = 0.6, lookup_seconds: float = 0.5):
        super().__init__(llm, tools)
        self.threshold = threshold
        self.lookup_seconds = lookup_seconds
        self.playbooks: list[Playbook] = []

    def route(self, vector: list[float]) -> tuple[Playbook | None, float]:
        best, score = None, -1.0
        for p in self.playbooks:
            s = cosine(vector, p.vector)
            if s > score:
                best, score = p, s
        return best, score

    @staticmethod
    def _bind(steps: Sequence[dict[str, Any]], question: str) -> list[dict[str, Any]]:
        """Re-bind entity arguments (the order id) to the current question."""
        order_id = extract_order_id(question)
        bound = []
        for step in steps:
            args = dict(step.get("args", {}))
            if "order_id" in args:
                if order_id is None:
                    raise ValueError("an order id is required to replay this playbook")
                args["order_id"] = order_id
            bound.append({"tool": step["tool"], "args": args})
        return bound

    def handle(self, question: str) -> Turn:
        self.llm.stats.reset()
        before = len(self.tools.calls)
        vector = embed(question)
        playbook, score = self.route(vector)
        order_id = extract_order_id(question)
        if playbook is not None and score >= self.threshold and order_id is not None:
            playbook.uses += 1
            steps = self._bind(playbook.steps, question)
            results = self._execute(steps)
            reply = self.llm.answer(question, results, playbook.reply_template)
            return Turn(self.name, question, reply, self.llm.stats.calls, self.llm.stats.seconds + self.lookup_seconds,
                        [c[0] for c in self.tools.calls[before:]], "hit",
                        f"similarity {score:.2f} to intent {playbook.intent!r}; steps replayed on live data, planning skipped")
        plan = self.llm.plan(question, self.tools.names, order_id)
        results = self._execute(plan["steps"])
        reply = self.llm.answer(question, results, plan["reply_template"])
        if order_id is not None and plan["steps"]:
            self.playbooks.append(Playbook(question, vector, plan["steps"], plan["reply_template"]))
        return Turn(self.name, question, reply, self.llm.stats.calls, self.llm.stats.seconds + self.lookup_seconds,
                    [c[0] for c in self.tools.calls[before:]], "miss",
                    "miss: planned + answered" + (", playbook stored" if order_id and plan["steps"] else "; no replayable plan"))
