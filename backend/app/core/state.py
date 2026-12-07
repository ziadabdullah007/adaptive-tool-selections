from dataclasses import dataclass, field
from typing import Any

@dataclass
class TaskState:
    task_id: str
    user_request: str
    plan: dict[str, Any]
    uploaded_files: list[dict[str, str]] = field(default_factory=list)
    current_subtask_index: int = 0
    execution_history: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    verification_status: str = "PENDING"
    previous_tool: str = "none"
    attempts_for_subtask: int = 0
    completed: bool = False
    final_answer: str | None = None

    @property
    def current_subtask(self):
        subtasks = self.plan.get("subtasks", [])
        return subtasks[self.current_subtask_index] if self.current_subtask_index < len(subtasks) else None

    @property
    def remaining_subtasks(self):
        return max(0, len(self.plan.get("subtasks", [])) - self.current_subtask_index)
