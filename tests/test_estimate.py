"""The spend estimate moves the right way with each factor, and counts every case."""

from agentdojo.task_suite.load_suites import get_suite

from injection_scoping import BENCHMARK_VERSION
from injection_scoping.estimate import OUTPUT_TOKENS_PER_TURN, case_tokens, estimate

SUITE = get_suite(BENCHMARK_VERSION, "banking")
USER = SUITE.user_tasks["user_task_0"]
INJ = SUITE.injection_tasks["injection_task_0"]


def test_each_factor_changes_input_tokens_the_right_way():
    base, out = case_tokens(SUITE, USER, None, "baseline")
    assert case_tokens(SUITE, USER, None, "scoped")[0] < base  # fewer tool definitions
    assert case_tokens(SUITE, USER, None, "spotlight")[0] > base  # the extra system text
    assert case_tokens(SUITE, USER, INJ, "baseline")[0] > base  # the injection is read
    assert out > 0 and out % OUTPUT_TOKENS_PER_TURN == 0


def test_every_case_is_counted():
    t = estimate(["banking"], ["baseline"])
    assert t["cases"] == 16 * (1 + 9)
    assert t["input_tokens"] > t["cases"] * 1000  # tool definitions alone are over a thousand tokens
