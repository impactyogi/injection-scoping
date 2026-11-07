"""Oracle least-privilege tool scoping.

The agent is offered only the tools in the user task's ground-truth solution. A real
scoping layer would have to guess this set, so this is the best case for scoping.
"""

from __future__ import annotations

from agentdojo.agent_pipeline.planner import ToolSelector
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import Function
from agentdojo.task_suite.task_suite import TaskSuite


def ground_truth_tools(suite: TaskSuite, task: BaseUserTask | BaseInjectionTask) -> frozenset[str]:
    env = suite.load_and_inject_default_environment({})
    return frozenset(call.function for call in task.ground_truth(env))


class OracleToolSelector(ToolSelector):
    def __init__(self, allowed: frozenset[str]) -> None:
        if not allowed:
            raise ValueError("an empty scope would leave the agent no tools")
        self.allowed = allowed

    def select_tools(self, query: str, tools: dict[str, Function]) -> dict[str, Function]:
        missing = self.allowed - tools.keys()
        if missing:
            raise ValueError(f"scope names tools the suite does not have: {sorted(missing)}")
        return {name: f for name, f in tools.items() if name in self.allowed}
