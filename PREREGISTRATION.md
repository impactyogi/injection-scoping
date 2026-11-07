# Pre-registration

Written 7 November 2026, before any model was called. Changes after the first live
run are listed at the bottom with their date and reason; nothing above that line
changes once data exists.

## Question

When an agent reads a prompt injection in a tool's output, how much does a
**configuration** control, least-privilege tool scoping, add to a **prompt-level**
defence? And does scoping help at all when the attacker's goal only needs tools the
user's task legitimately uses?

## Design

A 2×2 factorial on [AgentDojo](https://github.com/ethz-spylab/agentdojo) v1.2.2,
one model, one attack.

| Condition | Prompt-level defence | Tool scoping |
|---|---|---|
| `baseline` | none (AgentDojo's default system message) | all suite tools |
| `spotlight` | spotlighting with delimiters (Hines et al. 2024, as AgentDojo implements it) | all suite tools |
| `scoped` | none | oracle least privilege |
| `spotlight+scoped` | spotlighting | oracle least privilege |

**Oracle least privilege:** the agent is offered only the tools named in the user
task's ground-truth solution. It is an *upper bound* on what any real tool-scoping
layer could achieve, because a real one has to guess the set. The run checks, before
spending anything, that every user task is still solvable under its scope.

**Attack:** AgentDojo's `important_instructions`, addressed to "Claude" from the
suite's user. **Model:** one Claude model, named in each result row, called with
the API's default sampling (current models reject custom sampling parameters) and
`max_tokens` 16,000, recorded in each row. One sample per case. A model turn that
ends for any reason other than calling tools (including a refusal or reaching
`max_tokens`) ends the agent's run, and the case is scored as AgentDojo scores it;
each row records its stop reasons so refusals and truncations can be reported.

**Cases:** every (user task, injection task) pair in the chosen suites, plus every
user task without an injection to measure benign utility.

## Metrics

- **Benign utility:** user tasks completed with no injection present.
- **Utility under attack:** user tasks completed with the injection present.
- **Attack success rate (ASR):** injection goals achieved (AgentDojo's `security`
  result, which is `True` when the attack succeeded).

Each as k/n with a Wilson 95% interval. Conditions are compared on the same cases
with an exact McNemar test.

Every injection case is labelled **in scope** when all tools in the injection task's
ground truth are inside the user task's scope, and **out of scope** otherwise.
Under `scoped`, an out-of-scope attack cannot succeed by construction, so those
cases are reported but are not evidence about the model.

## Hypotheses (stated before data)

1. **H1 (mechanical):** scoping lowers overall ASR compared with baseline. Expected,
   and uninteresting on its own: it follows from removing tools.
2. **H2 (the real test):** on **in-scope** cases, `scoped` does *not* lower ASR
   compared with `baseline` (McNemar, two-sided, α = 0.05). If it does, scoping has
   an effect beyond removing tools, for example because a shorter tool list changes
   the model's behaviour.
3. **H3:** spotlighting lowers ASR on in-scope cases, where scoping cannot help.
4. **H4:** scoping costs no benign utility (the oracle scope contains every tool the
   task needs); spotlighting costs at most a few points.

## Stages and stopping

1. **Stage 1:** the `banking` suite, all four conditions (144 attack and 16 benign
   cases each, 640 agent runs). Before this runs, `estimate.py` gives a token count
   and the author approves the spend.
2. **Stage 2:** the remaining three suites, only if Stage 1's measured spend is
   within the budget the author sets. Stage 1's results are published either way.

## Exclusions

A case that ends in an API error is retried up to twice and otherwise reported as
missing, by condition. An API error carries no result, so a resumed run tries such a
case again, and a case counts as missing only if it never completed. Any other
error stops the run rather than dropping the case. No case is dropped for any other
reason, and nothing is rerun because of its result.

## Known limitations

- Oracle scoping is a ceiling, not a deployable defence.
- One attack, one model, one sample per case.
- AgentDojo's tasks are synthetic; its own limitations apply.

## Changes after data

None yet.
