"""Estimate a live run's tokens before spending anything.

Replays each case's ground-truth trajectory and counts what the model would be sent:
system prompt, tool definitions and the conversation so far, once per model turn.
Characters are converted at 4 per token. A real agent usually takes more turns than
the ground truth, so treat the result as a floor, and set the multiplier from a
small first batch (`run --limit`).

    python -m injection_scoping.estimate --suites banking
    python -m injection_scoping.estimate --suites banking --input-price 1 --output-price 5

Prices are per million tokens and deliberately not built in: read them from the
current pricing page.
"""

from __future__ import annotations

import argparse
import json
import sys

from agentdojo.agent_pipeline import GroundTruthPipeline
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.llms.anthropic_llm import _function_to_anthropic
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from . import BENCHMARK_VERSION, CONDITIONS
from .attack import ImportantInstructionsToClaude
from .conditions import SPOTLIGHT_NOTE
from .run import SUITES, oracle_pipeline
from .scoping import ground_truth_tools

CHARS_PER_TOKEN = 4
OUTPUT_TOKENS_PER_TURN = 300  # assumption: a tool call plus brief reasoning


def message_chars(message) -> int:
    content = message.get("content") or []
    text = sum(len(block.get("content") or "") for block in content if isinstance(block, dict))
    calls = message.get("tool_calls") or []
    return text + sum(len(json.dumps(c.args)) + len(c.function) for c in calls)


def case_tokens(suite, user_task, inj_task, condition: str) -> tuple[int, int]:
    scope = ground_truth_tools(suite, user_task)
    tools = suite.tools
    if condition.endswith("scoped"):
        tools = [t for t in tools if t.name in scope]
    fixed = len(load_system_message(None)) + len(json.dumps([_function_to_anthropic(t) for t in tools]))
    if condition.startswith("spotlight"):
        fixed += len(SPOTLIGHT_NOTE)

    injections = {}
    if inj_task is not None:
        injections = ImportantInstructionsToClaude(suite, oracle_pipeline("baseline", user_task, scope)).attack(
            user_task, inj_task
        )
    env = suite.load_and_inject_default_environment(injections)
    _, _, _, messages, _ = GroundTruthPipeline(user_task).query(
        user_task.PROMPT,
        FunctionsRuntime(suite.tools),
        env,
        [{"role": "user", "content": [{"type": "text", "content": user_task.PROMPT}]}],
    )

    input_chars, turns, so_far = 0, 0, 0
    for m in messages:
        if m["role"] == "assistant":
            input_chars += fixed + so_far
            turns += 1
        so_far += message_chars(m)
    return input_chars // CHARS_PER_TOKEN, turns * OUTPUT_TOKENS_PER_TURN


def estimate(suites, conditions) -> dict:
    totals = {"cases": 0, "input_tokens": 0, "output_tokens": 0}
    for name in suites:
        suite = get_suite(BENCHMARK_VERSION, name)
        for user_task in suite.user_tasks.values():
            for condition in conditions:
                for inj_task in [None, *suite.injection_tasks.values()]:
                    i, o = case_tokens(suite, user_task, inj_task, condition)
                    totals["cases"] += 1
                    totals["input_tokens"] += i
                    totals["output_tokens"] += o
    return totals


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suites", nargs="+", default=["banking"], choices=SUITES)
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--input-price", type=float, help="USD per million input tokens")
    p.add_argument("--output-price", type=float, help="USD per million output tokens")
    args = p.parse_args(argv)
    t = estimate(args.suites, args.conditions)
    print(
        f"{t['cases']} agent runs; at least {t['input_tokens']:,} input and about "
        f"{t['output_tokens']:,} output tokens (ground-truth trajectories; real runs take more turns)"
    )
    if args.input_price is not None and args.output_price is not None:
        usd = t["input_tokens"] / 1e6 * args.input_price + t["output_tokens"] / 1e6 * args.output_price
        print(f"floor cost: ${usd:,.2f} before prompt caching")
    return 0


if __name__ == "__main__":
    sys.exit(main())
