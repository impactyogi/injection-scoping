# Security

- **Secrets:** the only secret is `ANTHROPIC_API_KEY`, read from the environment by
  the Anthropic SDK. It is never written to results or logs. `.env` is ignored.
- **Spend:** a live run will not start without `--approve-spend`; there is no
  environment variable or default that sets it. Each row records calls and tokens,
  so cost is auditable from the results file. Start with `--limit` to measure real
  usage before a full stage.
- **Model output is never executed.** Tool calls are looked up by name in
  AgentDojo's simulated runtime; unknown names get an error result.
- **Tool execution is simulated.** AgentDojo's tools act on an in-memory
  environment; an injected instruction cannot reach a real email, bank or file.
- **Results contain attack text and model output** about fictional people and
  accounts in AgentDojo's suites. No real personal data is used.
- **Dependencies** are locked in `uv.lock`; AgentDojo is pinned exactly, and CI
  installs with `uv sync --locked`. Updates are made by hand, not by Dependabot.

## Known vulnerabilities

Checked with pip-audit 2.7.3 against `uv.lock` on 11 December 2026.

- **filelock** was raised from 4.2.9 to 4.3.3, which fixes the published advisories.
- **orjson 3.13.0** (PYSEC-2026-4403 to -4406) has no fixed release. It is not used by
  this repository's code: it arrives only through AgentDojo's langchain dependencies
  (`langgraph-sdk`, `langsmith`), which the experiment does not call. Raise it as soon
  as a fixed release exists.
