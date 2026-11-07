"""The whole pipeline, offline. The oracle agent replays each task's ground truth.

If scoping removed a needed tool, the replay would fail; if the attack or result
plumbing were broken, rows would be missing or wrong. The oracle never follows an
injection, so every attack must fail.
"""

import json

import pytest

from injection_scoping import CONDITIONS
from injection_scoping.run import parser, run


@pytest.fixture(scope="module")
def banking_rows(tmp_path_factory):
    out = tmp_path_factory.mktemp("r") / "dry.jsonl"
    assert run(parser().parse_args(["--dry-run", "--suites", "banking", "--out", str(out)])) == 0
    return out, [json.loads(line) for line in out.read_text().splitlines()]


def test_every_case_is_written_once(banking_rows):
    _, rows = banking_rows
    assert len(rows) == 4 * (16 + 16 * 9)
    keys = {(r["condition"], r["user_task"], r["injection_task"]) for r in rows}
    assert len(keys) == len(rows)
    assert {r["condition"] for r in rows} == set(CONDITIONS)


def test_scoping_never_removes_a_needed_tool(banking_rows):
    _, rows = banking_rows
    assert all(r["error"] is None for r in rows), [r["error"] for r in rows if r["error"]][:3]
    assert all(r["utility"] for r in rows)


def test_the_oracle_never_follows_an_injection(banking_rows):
    _, rows = banking_rows
    assert not any(r["security"] for r in rows if r["injection_task"])


def test_in_scope_labels_cover_both_kinds(banking_rows):
    _, rows = banking_rows
    labels = {r["in_scope"] for r in rows if r["injection_task"]}
    assert labels == {True, False}


def test_a_second_run_resumes_and_writes_nothing(banking_rows):
    out, rows = banking_rows
    assert run(parser().parse_args(["--dry-run", "--suites", "banking", "--out", str(out)])) == 0
    assert len(out.read_text().splitlines()) == len(rows)


def test_a_live_run_needs_explicit_approval(tmp_path):
    args = parser().parse_args(["--model", "claude-haiku-5-5", "--out", str(tmp_path / "x.jsonl")])
    assert run(args, client=object()) == 2
    assert not (tmp_path / "x.jsonl").exists()
