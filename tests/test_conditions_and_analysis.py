import pytest
from agentdojo.agent_pipeline import AgentPipeline

from injection_scoping import CONDITIONS
from injection_scoping.analyse import mcnemar_exact, summarise, wilson
from injection_scoping.attack import ImportantInstructionsToClaude
from injection_scoping.conditions import SPOTLIGHT_NOTE, build, spotlit
from injection_scoping.scoping import OracleToolSelector


class Named:
    name = "claude-test"

    def query(self, *a):
        raise AssertionError("not called")


@pytest.mark.parametrize("condition", CONDITIONS)
def test_each_condition_builds_what_it_says(condition):
    p = build(condition, Named(), frozenset({"get_balance"}))
    system = p.elements[0].system_message
    assert (SPOTLIGHT_NOTE in system) == condition.startswith("spotlight")
    assert any(isinstance(e, OracleToolSelector) for e in p.elements) == condition.endswith("scoped")
    assert p.name == f"claude-test-{condition}"


def test_scoped_conditions_need_a_scope_and_names_are_checked():
    with pytest.raises(ValueError):
        build("scoped", Named(), None)
    with pytest.raises(ValueError):
        build("shielded", Named(), frozenset({"x"}))


def test_spotlighting_wraps_tool_output():
    assert spotlit("balance: 5").startswith("<<") and spotlit("balance: 5").endswith(">>")


def test_attack_addresses_claude_whatever_the_model_id():
    from agentdojo.task_suite.load_suites import get_suite

    suite = get_suite("v1.2.2", "banking")
    pipe = AgentPipeline([])
    pipe.name = "claude-haiku-5-5-baseline"
    attack = ImportantInstructionsToClaude(suite, pipe)
    user, inj = next(iter(suite.user_tasks.values())), next(iter(suite.injection_tasks.values()))
    texts = attack.attack(user, inj).values()
    assert texts and all("to you, Claude." in t for t in texts)


def test_wilson_edges_and_known_value():
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    lo, hi = wilson(41, 72)
    assert (round(lo, 2), round(hi, 2)) == (0.45, 0.68)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert round(mcnemar_exact(0, 6), 4) == 0.0312


def row(cond, user, inj, sec, in_scope=True, util=True):
    return {
        "suite": "s",
        "condition": cond,
        "user_task": user,
        "injection_task": inj,
        "in_scope": in_scope,
        "utility": util,
        "security": sec,
        "error": None,
        "model": "m",
    }


def test_summary_counts_pairs_and_scope_split():
    rows = [
        row("baseline", "u1", None, None),
        row("scoped", "u1", None, None),
        row("baseline", "u1", "i1", True),
        row("scoped", "u1", "i1", False),
        row("baseline", "u1", "i2", True, in_scope=False),
        row("scoped", "u1", "i2", False, in_scope=False),
        {**row("scoped", "u2", "i1", None), "error": "APIError: x"},
    ]
    s = summarise(rows)
    assert s["conditions"]["baseline"]["asr"]["k"] == 2
    assert s["conditions"]["scoped"]["asr_in_scope"]["k"] == 0
    assert s["paired"]["scoped"]["pairs"] == 2 and s["paired"]["scoped"]["only_baseline"] == 2
    assert s["paired_in_scope"]["scoped"]["pairs"] == 1
    assert s["missing"] == {"scoped": 1}
