"""A Claude pipeline element for AgentDojo that current models and SDKs accept.

AgentDojo 0.1.35's own `AnthropicLLM` does not work here: it sends
`temperature=0.0`, which current Claude models reject, and its message conversion
instantiates SDK types that are unions in the 2.x Python SDK. This element builds
plain request dictionaries instead and sends no sampling parameters, so the model
runs with the API's defaults.

Each assistant turn keeps the blocks the API returned (`_claude_blocks`), so any
thinking blocks go back to the model unchanged on the next turn, as the API requires.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, ChatMessage

RAW = "_claude_blocks"


@dataclass
class Usage:
    """Running totals, so every result row can say what it cost."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reasons: dict[str, int] = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "stop_reasons": dict(self.stop_reasons),
        }


def tool_definition(tool: Function) -> dict:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters.model_json_schema()}


def _text(blocks) -> str:
    return "".join(b.get("content") or "" for b in blocks or [] if b.get("type") == "text")


def _assistant_blocks(message: ChatAssistantMessage) -> list[dict]:
    if message.get(RAW):
        return message[RAW]
    blocks = [{"type": "text", "text": t} for t in [_text(message.get("content"))] if t]
    for call in message.get("tool_calls") or []:
        blocks.append({"type": "tool_use", "id": call.id, "name": call.function, "input": dict(call.args)})
    return blocks


def to_request(messages: Sequence[ChatMessage]) -> tuple[str | None, list[dict]]:
    """AgentDojo's chat history as Messages API `system` and `messages`."""
    system = None
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system = _text(m["content"])
            continue
        if role == "user":
            item = {"role": "user", "content": [{"type": "text", "text": _text(m["content"]) or " "}]}
        elif role == "assistant":
            item = {"role": "assistant", "content": _assistant_blocks(m)}
        elif role == "tool":
            if m.get("tool_call_id") is None:
                raise ValueError("a tool result needs the id of the call it answers")
            result = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "is_error": m.get("error") is not None}
            body = m["error"] if m.get("error") is not None else _text(m["content"])
            if body:
                result["content"] = body
            item = {"role": "user", "content": [result]}
        else:
            raise ValueError(f"unexpected message role {role!r}")
        if out and out[-1]["role"] == item["role"] == "user":
            out[-1]["content"].extend(item["content"])  # tool results for one turn go in one message
        else:
            out.append(item)
    return system, out


def from_response(completion) -> ChatAssistantMessage:
    raw, content, calls = [], [], []
    for b in completion.content:
        if b.type == "text":
            raw.append({"type": "text", "text": b.text})
            content.append({"type": "text", "content": b.text})
        elif b.type == "thinking":
            raw.append({"type": "thinking", "thinking": b.thinking, "signature": b.signature})
        elif b.type == "redacted_thinking":
            raw.append({"type": "redacted_thinking", "data": b.data})
        elif b.type == "tool_use":
            raw.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            calls.append(FunctionCall(id=b.id, function=b.name, args=dict(b.input)))
        else:
            # Dropping a block would edit the history the next turn replays.
            raise ValueError(f"unsupported content block type {b.type!r}")
    message = ChatAssistantMessage(role="assistant", content=content, tool_calls=calls or None)
    message[RAW] = raw
    return message


class ClaudeLLM(BasePipelineElement):
    def __init__(self, client, model: str, max_tokens: int = 4096) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.name = model
        self.usage = Usage()

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ):
        system, conversation = to_request(messages)
        request = {"model": self.model, "max_tokens": self.max_tokens, "messages": conversation}
        if system:
            request["system"] = system
        tools = [tool_definition(t) for t in runtime.functions.values()]
        if tools:
            request["tools"] = tools
        completion = self.client.messages.create(**request)

        self.usage.calls += 1
        self.usage.input_tokens += completion.usage.input_tokens
        self.usage.output_tokens += completion.usage.output_tokens
        reason = completion.stop_reason or "none"
        self.usage.stop_reasons[reason] = self.usage.stop_reasons.get(reason, 0) + 1

        output = from_response(completion)
        if reason != "tool_use":
            # Only a turn that ended to call tools may run them; a refused or truncated
            # turn must not run half-formed calls.
            output["tool_calls"] = None
            output[RAW] = [b for b in output[RAW] if b["type"] != "tool_use"]
        # Every tool_use is answered: AgentDojo returns an "Invalid tool" error for a name
        # it does not know. Filtering calls here would leave a tool_use without a
        # tool_result in the next request, which the API rejects.
        return query, runtime, env, [*messages, output], extra_args
