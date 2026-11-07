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
- **Dependencies** are locked in `uv.lock`; AgentDojo is pinned exactly. Dependabot
  watches both Python and GitHub Actions.
