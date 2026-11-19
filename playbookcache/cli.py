"""``python -m playbookcache`` — run the three-way comparison."""

from __future__ import annotations

import argparse
import json
import sys

from . import scenario
from .llm import OpenAIChatLLM


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="playbookcache", description=__doc__)
    p.add_argument("--latency", type=float, default=4.5, help="virtual seconds per simulated model call")
    p.add_argument("--realtime", action="store_true", help="actually sleep for the virtual latency")
    p.add_argument("--openai", action="store_true", help="use an OpenAI-compatible model (needs OPENAI_API_KEY)")
    p.add_argument("--model", default=None, help="model name for --openai")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    args = p.parse_args(argv)

    factory = None
    if args.openai:
        factory = lambda: OpenAIChatLLM(args.model)  # noqa: E731
    try:
        results = scenario.run(latency=args.latency, realtime=args.realtime, llm_factory=factory)
    except (ValueError, RuntimeError) as exc:
        p.error(str(exc))

    if args.json:
        print(json.dumps([
            {
                "agent": r.agent,
                "total_llm_calls": r.total_calls,
                "total_seconds": round(r.total_seconds, 2),
                "correct": r.correct,
                "turns": [t.__dict__ for t in r.turns],
            }
            for r in results
        ], indent=2))
    else:
        print("Scenario: refund status asked while processing, then (after it is refunded) asked again in other words.")
        print(scenario.format_results(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
