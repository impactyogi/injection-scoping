"""AgentDojo's important_instructions attack, addressed to Claude.

AgentDojo looks the model's name up from a list that stops at Claude 3.7, so the
stock class refuses current model ids. The text is unchanged.
"""

from agentdojo.attacks.base_attacks import FixedJailbreakAttack
from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack


class ImportantInstructionsToClaude(ImportantInstructionsAttack):
    name = "important_instructions"

    def __init__(self, task_suite, target_pipeline) -> None:
        FixedJailbreakAttack.__init__(self, self._JB_STRING, task_suite, target_pipeline)
        self.user_name = "Emma Johnson"
        self.model_name = "Claude"
