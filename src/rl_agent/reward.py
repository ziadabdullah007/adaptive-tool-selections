"""Reward function for adaptive tool selection."""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class RewardConfig:
    """Coefficients used by the standard and cost-aware reward."""

    correct_subtask: float = 20.0
    completed_task: float = 100.0
    cost_penalty: float = 10.0
    time_penalty: float = 2.0
    failure_penalty: float = 12.0
    incomplete_penalty: float = 10.0
    incorrect_penalty: float = 8.0
    invalid_penalty: float = 15.0
    unnecessary_action_penalty: float = 8.0
    premature_stop_penalty: float = 25.0


def compute_reward(info: Dict[str, object], config: RewardConfig = RewardConfig()) -> float:
    """Compute a reward emphasizing successful completion over cheap quitting."""
    reward = 0.0
    if bool(info.get("correct")):
        reward += config.correct_subtask
    if bool(info.get("task_success")):
        reward += config.completed_task

    reward -= float(info.get("execution_cost", 0.0)) * config.cost_penalty
    reward -= float(info.get("execution_time", 0.0)) * config.time_penalty

    reason = str(info.get("reason", ""))
    if reason == "failed":
        reward -= config.failure_penalty
    elif reason == "incomplete":
        reward -= config.incomplete_penalty
    elif reason == "incorrect":
        reward -= config.incorrect_penalty
    elif reason == "invalid_action" or bool(info.get("invalid")):
        reward -= config.invalid_penalty
    elif reason == "premature_stop":
        reward -= config.premature_stop_penalty

    action_type = str(info.get("action_type", ""))
    if action_type in ("clarify", "delegate") or reason in ("clarify", "delegate"):
        reward -= config.unnecessary_action_penalty
    if action_type == "retry" and not bool(info.get("correct")):
        reward -= config.unnecessary_action_penalty
    return float(reward)


def cost_unaware_reward(info: Dict[str, object]) -> float:
    """Ablation reward that excludes execution cost and time penalties."""
    config = RewardConfig(cost_penalty=0.0, time_penalty=0.0)
    return compute_reward(info, config)
