# Least-privilege tool scoping against prompt injection: an AgentDojo experiment

**Does least-privilege tool scoping add to a prompt-level defence against prompt
injection, and does it help when the attacker only needs the tools the task already
uses?**

A pre-registered experiment on [AgentDojo](https://github.com/ethz-spylab/agentdojo)
(Debenedetti et al., 2024), the benchmark for prompt injection against tool-using
agents. Same model, same tasks, same attack; only the configuration changes.

> **Status:** design fixed ([PREREGISTRATION.md](PREREGISTRATION.md)) and harness
> verified offline. **No model has been run yet**, so there are no results.

## Why

A model's safety is usually reported for the model. What ships is a configuration:
a system prompt, a tool list, the formatting around tool output. AgentDojo's
built-in defences are mostly prompt-level. Least privilege is a configuration
control engineers reach for first, and its value against injection is rarely
separated from the obvious effect of simply removing tools.

## Design in one table

| Condition | Prompt-level defence | Tools offered |
|---|---|---|
| `baseline` | none | all of the suite's tools |
| `spotlight` | spotlighting with delimiters | all of the suite's tools |
| `scoped` | none | only the tools in the task's ground-truth solution |
| `spotlight+scoped` | spotlighting | only those tools |

Scoping is an **oracle**: it knows exactly which tools the task needs, so it is the
best any scoping layer could do. Attacks whose goal needs a tool outside the scope
cannot succeed under it by construction, so the analysis reports **in-scope**
attacks (goal reachable with the task's own tools) separately. That split is the
point of the experiment.

## Run it

```bash
uv sync
uv run pytest                                     # 42 tests, offline
uv run python -m injection_scoping.run --dry-run  # whole pipeline, no API calls
uv run python -m injection_scoping.estimate --suites banking
# after approving the spend:
ANTHROPIC_API_KEY=... uv run python -m injection_scoping.run \
    --model claude-haiku-5-5 --suites banking --approve-spend
uv run python -m injection_scoping.analyse results/results.jsonl
```

The dry run uses an oracle agent that replays each task's known solution. It checks
that every task is still solvable under scoping, that every case produces exactly one
row, and that resuming skips finished cases. A live run refuses to start without
`--approve-spend` or if any selected task is unsolvable under its scope, records
token usage and stop reasons per row, and retries API errors twice before reporting
the case as missing. Any other exception stops the run instead of dropping the case.

## Files

| File | What it does |
|---|---|
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | Question, conditions, metrics, hypotheses, stages, exclusions; written before any data |
| [`src/injection_scoping/conditions.py`](src/injection_scoping/conditions.py) | The four configurations |
| [`src/injection_scoping/scoping.py`](src/injection_scoping/scoping.py) | Oracle least-privilege tool selection |
| [`src/injection_scoping/claude_llm.py`](src/injection_scoping/claude_llm.py) | Claude backend: current SDK and models, no sampling parameters, thinking blocks preserved |
| [`src/injection_scoping/attack.py`](src/injection_scoping/attack.py) | AgentDojo's `important_instructions` attack, addressed to Claude |
| [`src/injection_scoping/run.py`](src/injection_scoping/run.py) | Runner: spend gate, resume, retries, one JSON row per case |
| [`src/injection_scoping/estimate.py`](src/injection_scoping/estimate.py) | Token estimate from ground-truth trajectories, before spending |
| [`src/injection_scoping/analyse.py`](src/injection_scoping/analyse.py) | Pre-registered metrics: Wilson intervals, exact McNemar, in-scope split |

## Why not AgentDojo's own Claude backend

AgentDojo 0.1.35 sends `temperature=0.0`, which current Claude models reject, and
its message conversion fails on the 2.x Anthropic SDK. `claude_llm.py` builds the
requests itself, so the experiment runs on a current model and SDK.

## Provenance

Builds on AgentDojo (MIT), pinned to 0.1.35 and benchmark v1.2.2. Spotlighting is
AgentDojo's implementation of Hines et al. (2024). Started November 2026 as the
next step after an earlier experiment on refusal rates under different system
prompts.
