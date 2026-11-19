"""Language-model adapters.

Two roles are asked of the model:

* **plan** — given a question and the list of tools, decide which tool calls
  are needed and how to phrase the reply (returns a JSON plan);
* **answer** — given the question and the tool results, write the reply.

``SimulatedLLM`` answers both deterministically and offline, and charges a
configurable virtual latency per call so the comparison shows *call counts*
and *time* without a network. ``OpenAIChatLLM`` sends the same prompts to an
OpenAI-compatible chat endpoint when ``OPENAI_API_KEY`` is set.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any


PLAN_PROMPT = """You are a support agent planner. Tools available: {tools}.
Question: {question}
Return JSON: {{"steps": [{{"tool": name, "args": {{...}}}}], "reply_template": "..."}}.
The reply template may reference tool results as {{tool_name.field}}."""

ANSWER_PROMPT = """You are a support agent. Question: {question}
Tool results (live data, authoritative): {results}
Reply shape: {reply_template}
Write one or two sentences answering the question with the current status."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Keep the bearer credential on the explicitly configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validate_plan(plan: Any, tools: list[str], order_id: str | None) -> dict[str, Any]:
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        raise ValueError("model plan must contain a steps list")
    template = plan.get("reply_template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("model plan must contain a nonempty reply_template")
    if len(plan["steps"]) > len(tools):
        raise ValueError("model plan contains too many tool calls")
    seen = set()
    for step in plan["steps"]:
        if not isinstance(step, dict) or step.get("tool") not in tools:
            raise ValueError("model plan names an unavailable tool")
        if step["tool"] in seen:
            raise ValueError("model plan repeats a tool")
        seen.add(step["tool"])
        args = step.get("args")
        if not isinstance(args, dict) or set(args) != {"order_id"}:
            raise ValueError("tool arguments must contain only order_id")
        if order_id is None or args["order_id"] != order_id:
            raise ValueError("tool order_id must match the current question")
    return plan


@dataclass
class LLMStats:
    calls: int = 0
    seconds: float = 0.0
    kinds: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.calls, self.seconds, self.kinds = 0, 0.0, []


class SimulatedLLM:
    """Deterministic stand-in for a chat model.

    ``latency`` is the virtual seconds charged per call (added to the stats,
    and optionally slept for with ``realtime=True``).
    """

    def __init__(self, latency: float = 4.5, realtime: bool = False):
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("latency must be finite and nonnegative")
        self.latency = latency
        self.realtime = realtime
        self.stats = LLMStats()

    def _charge(self, kind: str) -> None:
        self.stats.calls += 1
        self.stats.seconds += self.latency
        self.stats.kinds.append(kind)
        if self.realtime:
            time.sleep(self.latency)

    def plan(self, question: str, tools: list[str], order_id: str | None) -> dict[str, Any]:
        self._charge("plan")
        q = question.lower()
        steps: list[dict[str, Any]] = []
        if order_id is not None and "lookup_order" in tools:
            steps.append({"tool": "lookup_order", "args": {"order_id": order_id}})
        if "refund" in q or "money" in q or "reimburs" in q:
            if order_id is not None and "get_refund_status" in tools:
                steps.append({"tool": "get_refund_status", "args": {"order_id": order_id}})
            template = "Your refund for order {get_refund_status.order_id} is currently {get_refund_status.refund_status}."
        else:
            template = "Order {lookup_order.order_id} is for {lookup_order.item} (${lookup_order.amount})."
        return {"steps": steps, "reply_template": template}

    def answer(self, question: str, results: dict[str, Any], reply_template: str) -> str:
        self._charge("answer")
        refund = results.get("get_refund_status")
        order = results.get("lookup_order")

        def render(match):
            tool, field_name = match.group(1).split(".")
            value = results.get(tool, {}).get(field_name)
            if value is None:
                raise ValueError("reply template references an unavailable tool field")
            return str(value)

        if not any(result.get("found") for result in results.values()):
            return "I couldn't find that order. Could you double-check the order number?"
        text = re.sub(r"\{([a-z_]+\.[a-z_]+)\}", render, reply_template)
        if refund and refund.get("found"):
            status = refund["refund_status"]
            if status == "processing" and refund.get("eta_days"):
                text += f" It should land in about {refund['eta_days']} days."
            if status == "refunded":
                text += " The money has been returned to your original payment method."
            return text
        if order and order.get("found"):
            return text
        return "I couldn't find that order. Could you double-check the order number?"


class OpenAIChatLLM(SimulatedLLM):
    """Sends the two prompts to an OpenAI-compatible chat completions endpoint.

    Requires ``OPENAI_API_KEY``; honours ``OPENAI_BASE_URL`` and ``OPENAI_MODEL``.
    Invalid plans fail explicitly. HTTP redirects are refused.
    """

    def __init__(self, model: str | None = None):
        super().__init__(latency=0.0)
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key or not self.api_key.strip():
            raise RuntimeError("OPENAI_API_KEY is not set")
        if any(char in self.api_key for char in "\r\n"):
            raise ValueError("OPENAI_API_KEY contains invalid header characters")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        parsed = urllib.parse.urlsplit(self.base)
        local_http = parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (parsed.scheme != "https" and not local_http) or not parsed.hostname:
            raise ValueError("OPENAI_BASE_URL must use HTTPS, or HTTP on loopback")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OPENAI_BASE_URL cannot contain credentials, query or fragment")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty string")
        self._opener = urllib.request.build_opener(_NoRedirect())

    def _chat(self, prompt: str, kind: str) -> str:
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(
            f"{self.base}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        self.stats.calls += 1
        self.stats.kinds.append(kind)
        try:
            with self._opener.open(req, timeout=60) as resp:
                raw = resp.read(1_048_577)
            if len(raw) > 1_048_576:
                raise ValueError("model response exceeds 1 MiB")
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("model response must contain nonempty text")
            return content
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"model request failed (HTTP {exc.code})") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError("model endpoint could not be reached") from None
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, IndexError, TypeError):
            raise ValueError("model response has invalid JSON or message structure") from None
        finally:
            self.stats.seconds += time.perf_counter() - t0

    def plan(self, question: str, tools: list[str], order_id: str | None) -> dict[str, Any]:
        raw = self._chat(PLAN_PROMPT.format(tools=", ".join(tools), question=question), "plan")
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            plan = json.loads(raw[start:end])
        except ValueError:
            raise ValueError("model did not return a JSON plan") from None
        return _validate_plan(plan, tools, order_id)

    def answer(self, question: str, results: dict[str, Any], reply_template: str) -> str:
        return self._chat(ANSWER_PROMPT.format(question=question, results=json.dumps(results),
                                             reply_template=reply_template), "answer")
