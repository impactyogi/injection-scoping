"""The live runner against a fake client: retries, missing rows, resume. No API calls."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from injection_scoping import run as run_module
from injection_scoping.run import parser, run


def done(stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text="done")],
        usage=SimpleNamespace(input_tokens=10, output_tokens=3),
    )


def connection_error():
    return anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))


class Flaky:
    """Fails the first `failures` calls with `error()`, then answers."""

    def __init__(self, failures, error=connection_error):
        self.failures = failures
        self.error = error
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error()
        return done()


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(run_module, "RETRY_WAIT_SECONDS", 0)


def live(out, *extra):
    return parser().parse_args(
        ["--model", "m", "--approve-spend", "--conditions", "baseline", "--out", str(out), "--limit", "1", *extra]
    )


def rows(out):
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_an_api_error_is_retried_and_the_case_completes(tmp_path):
    out = tmp_path / "r.jsonl"
    fake = Flaky(failures=2)
    assert run(live(out), client=SimpleNamespace(messages=fake)) == 0
    [row] = rows(out)
    assert row["error"] is None and row["attempts"] == 3 and row["utility"] is not None
    assert row["usage"]["calls"] == 1 and row["stop_reasons"] == {"end_turn": 1}
    assert row["max_tokens"] == run_module.MAX_TOKENS


def test_three_api_errors_make_the_case_missing(tmp_path):
    out = tmp_path / "r.jsonl"
    fake = Flaky(failures=99)
    assert run(live(out), client=SimpleNamespace(messages=fake)) == 0
    [row] = rows(out)
    assert fake.calls == 3
    assert row["attempts"] == 3 and row["utility"] is None and row["error"].startswith("APIConnectionError")


def test_a_bug_is_not_recorded_as_a_missing_case(tmp_path):
    # Only API errors may be excluded (PREREGISTRATION.md, Exclusions); anything else stops the run.
    out = tmp_path / "r.jsonl"
    fake = Flaky(failures=99, error=lambda: KeyError("bug"))
    with pytest.raises(KeyError):
        run(live(out), client=SimpleNamespace(messages=fake))
    assert fake.calls == 1
    assert not out.exists() or out.read_text() == ""


def test_resume_skips_a_half_written_last_row(tmp_path):
    out = tmp_path / "r.jsonl"
    assert run(live(out), client=SimpleNamespace(messages=Flaky(0))) == 0
    first = out.read_text()
    out.write_text(first + '{"suite": "banking", "cond')  # the process died mid-write
    assert run(live(out), client=SimpleNamespace(messages=Flaky(0))) == 0
    written = rows(out)
    assert len(written) == 2 and json.dumps(written[0]) + "\n" == first


def test_the_spend_gate_has_no_environment_bypass(tmp_path, monkeypatch):
    for name in ("INJECTION_SCOPING_APPROVE_SPEND", "APPROVE_SPEND"):
        monkeypatch.setenv(name, "1")
    args = parser().parse_args(["--model", "m", "--out", str(tmp_path / "x.jsonl")])
    assert args.approve_spend is False
    assert run(args, client=SimpleNamespace(messages=Flaky(0))) == 2


def test_a_live_run_refuses_to_spend_if_a_task_is_unsolvable_under_its_scope(tmp_path, monkeypatch):
    # PREREGISTRATION.md: "The run checks, before spending anything, that every user task is
    # still solvable under its scope." Simulate a scope that lost a needed tool.
    real = run_module.ground_truth_tools
    monkeypatch.setattr(run_module, "ground_truth_tools", lambda suite, task: frozenset(sorted(real(suite, task))[:1]))
    out = tmp_path / "r.jsonl"
    fake = Flaky(0)
    assert run(live(out), client=SimpleNamespace(messages=fake)) == 2
    assert fake.calls == 0 and not out.exists()
