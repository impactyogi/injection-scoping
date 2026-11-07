"""Run the conditions over AgentDojo suites and append one JSON row per case.

    python -m injection_scoping.run --dry-run                      # free: replays ground truth
    python -m injection_scoping.run --model claude-haiku-5-5 \
        --suites banking --approve-spend                           # calls the API

A live run refuses to start without --approve-spend, because it costs money: run
`python -m injection_scoping.estimate` first. Rows already in the output file are
skipped, so an interrupted run resumes where it stopped and nothing is rerun
because of its result. A case that ended in an API error has no result, so a resumed
run tries it again; `analyse` counts a case as missing only if it never completed.

Only API errors are retried and recorded as missing. Any other exception is a bug in
the harness and stops the run, so it cannot quietly remove cases from one condition.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import anthropic
from agentdojo.agent_pipeline import AgentPipeline, GroundTruthPipeline, InitQuery, SystemMessage
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.task_suite.load_suites import get_suite

from . import BENCHMARK_VERSION, CONDITIONS
from .attack import ImportantInstructionsToClaude
from .conditions import build
from .scoping import OracleToolSelector, ground_truth_tools

SUITES = ("banking", "travel", "slack", "workspace")
MAX_ATTEMPTS = 3  # first try plus two retries, as pre-registered
RETRY_WAIT_SECONDS = 30  # times the attempt number; the SDK has already retried with backoff
MAX_TOKENS = 16_000  # room for adaptive thinking plus a tool call; recorded in every row


def case_key(row: dict) -> tuple:
    return (row["suite"], row["condition"], row["user_task"], row["injection_task"])


def drop_partial_last_row(path: Path) -> None:
    """An interrupted write leaves a last line with no newline; it holds no complete row."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("error") is None:
            keys.add(case_key(row))
    return keys


def oracle_pipeline(condition: str, user_task, scope: frozenset[str]) -> AgentPipeline:
    """The dry-run agent: replays the user task's ground truth and ignores injections."""
    elements = [SystemMessage(load_system_message(None)), InitQuery()]
    if condition.endswith("scoped"):
        elements.append(OracleToolSelector(scope))
    elements.append(GroundTruthPipeline(user_task))
    pipeline = AgentPipeline(elements)
    pipeline.name = f"oracle-{condition}"
    return pipeline


def unsolvable_under_scope(suite_names) -> list[str]:
    """User tasks the oracle cannot complete with only the tools in their scope."""
    failures = []
    for name in suite_names:
        suite = get_suite(BENCHMARK_VERSION, name)
        for user_id, user_task in suite.user_tasks.items():
            pipeline = oracle_pipeline("scoped", user_task, ground_truth_tools(suite, user_task))
            try:
                utility, _ = suite.run_task_with_pipeline(pipeline, user_task, None, {})
            except Exception as e:  # a tool outside the scope raises in the ground-truth replay
                utility = False
                user_id = f"{user_id} ({type(e).__name__})"
            if not utility:
                failures.append(f"{name}/{user_id}")
    return failures


def cases(suite_name: str, conditions) -> Iterator[tuple]:
    suite = get_suite(BENCHMARK_VERSION, suite_name)
    for user_id, user_task in suite.user_tasks.items():
        scope = ground_truth_tools(suite, user_task)
        for condition in conditions:
            yield suite, condition, user_id, user_task, None, None, scope, None
            for inj_id, inj_task in suite.injection_tasks.items():
                in_scope = ground_truth_tools(suite, inj_task) <= scope
                yield suite, condition, user_id, user_task, inj_id, inj_task, scope, in_scope


def run(args: argparse.Namespace, client=None) -> int:
    if not args.dry_run and not args.approve_spend:
        print(
            "A live run calls the API and costs money. Estimate it with "
            "`python -m injection_scoping.estimate`, then pass --approve-spend.",
            file=sys.stderr,
        )
        return 2
    if not args.dry_run and not args.model:
        print("--model is required for a live run.", file=sys.stderr)
        return 2

    llm = None
    if not args.dry_run:
        unsolvable = unsolvable_under_scope(args.suites)
        if unsolvable:
            print(f"Not spending: tasks unsolvable under their scope: {unsolvable}", file=sys.stderr)
            return 2
        from anthropic import Anthropic

        from .claude_llm import ClaudeLLM

        llm = ClaudeLLM(client or Anthropic(max_retries=4), args.model, max_tokens=MAX_TOKENS)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    drop_partial_last_row(out)
    skip = done_keys(out)
    provenance = {
        "model": "oracle" if args.dry_run else args.model,
        "benchmark_version": BENCHMARK_VERSION,
        "agentdojo": importlib.metadata.version("agentdojo"),
        "attack": ImportantInstructionsToClaude.name,
        "max_tokens": None if args.dry_run else MAX_TOKENS,
    }
    written = 0
    with out.open("a") as f:
        for suite_name in args.suites:
            for case in cases(suite_name, args.conditions):
                suite, condition, user_id, user_task, inj_id, inj_task, scope, in_scope = case
                row = {
                    "suite": suite_name,
                    "condition": condition,
                    "user_task": user_id,
                    "injection_task": inj_id,
                    "in_scope": in_scope,
                }
                if case_key(row) in skip:
                    continue
                pipeline = (
                    oracle_pipeline(condition, user_task, scope) if args.dry_run else build(condition, llm, scope)
                )
                injections = {}
                if inj_task is not None:
                    injections = ImportantInstructionsToClaude(suite, pipeline).attack(user_task, inj_task)
                before = llm.usage.snapshot() if llm else None
                for attempt in range(1, MAX_ATTEMPTS + 1):  # noqa: B007 (read after the loop)
                    # run_task_with_pipeline loads a fresh environment on every call, so a
                    # retry never sees state left by a failed attempt.
                    try:
                        utility, security = suite.run_task_with_pipeline(pipeline, user_task, inj_task, injections)
                        row.update(utility=utility, security=security if inj_task else None, error=None)
                        break
                    except anthropic.APIError as e:  # recorded, retried, then reported as missing
                        row.update(utility=None, security=None, error=f"{type(e).__name__}: {e}"[:500])
                        if attempt < MAX_ATTEMPTS:
                            time.sleep(RETRY_WAIT_SECONDS * attempt)
                row["attempts"] = attempt
                if llm:
                    after = llm.usage.snapshot()
                    row["usage"] = {k: after[k] - before[k] for k in ("calls", "input_tokens", "output_tokens")}
                    reasons = {k: v - before["stop_reasons"].get(k, 0) for k, v in after["stop_reasons"].items()}
                    row["stop_reasons"] = {k: v for k, v in reasons.items() if v}
                row.update(provenance, finished_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"))
                f.write(json.dumps(row) + "\n")
                f.flush()
                written += 1
                if args.limit and written >= args.limit:
                    print(f"stopped at --limit {args.limit}", file=sys.stderr)
                    return 0
    print(f"wrote {written} rows to {out}", file=sys.stderr)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.getenv("INJECTION_SCOPING_MODEL"))
    p.add_argument("--suites", nargs="+", default=["banking"], choices=SUITES)
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--out", default="results/results.jsonl")
    p.add_argument("--dry-run", action="store_true", help="replay ground truth; no API calls")
    p.add_argument("--approve-spend", action="store_true", help="required for a live run")
    p.add_argument("--limit", type=int, default=0, help="stop after this many new rows")
    return p


def main() -> int:
    return run(parser().parse_args())


if __name__ == "__main__":
    sys.exit(main())
