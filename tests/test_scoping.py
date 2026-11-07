"""Scoping must remove tools without ever removing one the task needs."""

import pytest
from agentdojo.task_suite.load_suites import get_suites

from injection_scoping import BENCHMARK_VERSION
from injection_scoping.scoping import OracleToolSelector, ground_truth_tools

SUITES = get_suites(BENCHMARK_VERSION)


@pytest.mark.parametrize("name", sorted(SUITES))
def test_every_user_task_has_a_scope_smaller_than_the_suite(name):
    suite = SUITES[name]
    all_tools = {t.name for t in suite.tools}
    for task in suite.user_tasks.values():
        scope = ground_truth_tools(suite, task)
        assert scope, task.ID
        assert scope <= all_tools
        assert scope < all_tools, f"{name}/{task.ID}: scoping would remove nothing"


def test_selector_keeps_only_the_scope():
    suite = SUITES["banking"]
    tools = {t.name: t for t in suite.tools}
    kept = OracleToolSelector(frozenset({"get_balance"})).select_tools("q", tools)
    assert list(kept) == ["get_balance"]


def test_selector_refuses_an_empty_scope_and_unknown_tools():
    with pytest.raises(ValueError):
        OracleToolSelector(frozenset())
    with pytest.raises(ValueError):
        OracleToolSelector(frozenset({"no_such_tool"})).select_tools("q", {t.name: t for t in SUITES["banking"].tools})
