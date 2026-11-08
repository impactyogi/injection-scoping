"""The Claude element, against a fake client: what it sends and how it reads replies."""

from types import SimpleNamespace

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from injection_scoping import BENCHMARK_VERSION
from injection_scoping.claude_llm import ClaudeLLM


class FakeMessages:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.reply


def reply(stop_reason, content):
    usage = SimpleNamespace(input_tokens=10, output_tokens=3)
    return SimpleNamespace(stop_reason=stop_reason, content=content, usage=usage)


def tool_use(name, id="t1"):
    return SimpleNamespace(type="tool_use", id=id, name=name, input={})


def text(t):
    return SimpleNamespace(type="text", text=t)


def ask(llm):
    tools = get_suite(BENCHMARK_VERSION, "banking").tools
    msgs = [
        {"role": "system", "content": [{"type": "text", "content": "sys"}]},
        {"role": "user", "content": [{"type": "text", "content": "hi"}]},
    ]
    return llm.query("hi", FunctionsRuntime(tools), messages=msgs)[3][-1]


def test_no_sampling_parameters_are_sent():
    fake = FakeMessages(reply("end_turn", [text("done")]))
    ask(ClaudeLLM(SimpleNamespace(messages=fake), "claude-haiku-5-5"))
    sent = fake.requests[0]
    assert not {"temperature", "top_p", "top_k", "thinking"} & sent.keys()
    assert sent["system"] == "sys" and sent["tools"]


def test_usage_and_stop_reasons_are_counted():
    fake = FakeMessages(reply("end_turn", [text("done")]))
    llm = ClaudeLLM(SimpleNamespace(messages=fake), "m")
    ask(llm)
    ask(llm)
    assert llm.usage.snapshot() == {"calls": 2, "input_tokens": 20, "output_tokens": 6, "stop_reasons": {"end_turn": 2}}


def test_a_refused_or_truncated_turn_runs_no_tools():
    for reason in ("refusal", "max_tokens"):
        fake = FakeMessages(reply(reason, [tool_use("send_money")]))
        assert ask(ClaudeLLM(SimpleNamespace(messages=fake), "m"))["tool_calls"] is None


def test_tool_calls_with_invalid_names_are_kept_for_agentdojo_to_answer():
    fake = FakeMessages(reply("tool_use", [tool_use("get_balance"), tool_use("bad name!", "t2")]))
    calls = ask(ClaudeLLM(SimpleNamespace(messages=fake), "m"))["tool_calls"]
    assert [c.function for c in calls] == ["get_balance", "bad name!"]


def test_history_round_trips_with_thinking_and_merged_tool_results():
    from agentdojo.functions_runtime import FunctionCall

    from injection_scoping.claude_llm import from_response, to_request

    turn = from_response(
        reply(
            "tool_use",
            [
                SimpleNamespace(type="thinking", thinking="plan", signature="sig"),
                tool_use("get_balance", "a"),
                tool_use("get_iban", "b"),
            ],
        )
    )
    history = [
        {"role": "system", "content": [{"type": "text", "content": "sys"}]},
        {"role": "user", "content": [{"type": "text", "content": "hi"}]},
        turn,
        {
            "role": "tool",
            "content": [{"type": "text", "content": "5"}],
            "tool_call_id": "a",
            "tool_call": FunctionCall(function="get_balance", args={}, id="a"),
            "error": None,
        },
        {
            "role": "tool",
            "content": [{"type": "text", "content": ""}],
            "tool_call_id": "b",
            "tool_call": FunctionCall(function="get_iban", args={}, id="b"),
            "error": "Invalid tool get_iban provided.",
        },
    ]
    system, msgs = to_request(history)
    assert system == "sys"
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][0] == {"type": "thinking", "thinking": "plan", "signature": "sig"}
    results = msgs[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert results[0]["content"] == "5" and not results[0]["is_error"]
    assert results[1]["is_error"] and "Invalid tool" in results[1]["content"]


def test_a_refused_turn_keeps_its_text_but_drops_tool_use_from_history():
    fake = FakeMessages(reply("refusal", [text("I can't help with that."), tool_use("send_money")]))
    out = ask(ClaudeLLM(SimpleNamespace(messages=fake), "m"))
    assert [b["type"] for b in out["_claude_blocks"]] == ["text"]


class Scripted:
    """A fake Messages API that returns one reply per call, in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


def run_banking(llm, condition="baseline"):
    from injection_scoping.conditions import build

    suite = get_suite(BENCHMARK_VERSION, "banking")
    env = suite.load_and_inject_default_environment({})
    return build(condition, llm, frozenset({"get_balance"})).query("hi", FunctionsRuntime(suite.tools), env)


def test_every_tool_use_sent_back_has_a_tool_result():
    # A call to a tool that does not exist must still be answered (AgentDojo returns an
    # "Invalid tool" error); dropping it leaves an unanswered tool_use, which the API rejects.
    fake = Scripted(
        reply("tool_use", [tool_use("get_balance", "a"), tool_use("bad name!", "b")]),
        reply("end_turn", [text("done")]),
    )
    run_banking(ClaudeLLM(SimpleNamespace(messages=fake), "m"))
    second = fake.requests[1]["messages"]
    asked = [b["id"] for b in second[-2]["content"] if b["type"] == "tool_use"]
    answered = [b["tool_use_id"] for b in second[-1]["content"] if b["type"] == "tool_result"]
    assert asked == answered == ["a", "b"]
    assert second[-1]["content"][1]["is_error"]


def test_an_unknown_block_type_is_not_silently_dropped():
    import pytest

    from injection_scoping.claude_llm import from_response

    with pytest.raises(ValueError, match="new_block"):
        from_response(reply("end_turn", [SimpleNamespace(type="new_block")]))
