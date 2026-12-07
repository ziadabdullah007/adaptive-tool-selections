"""Proposed shared contract, preserving the plan's mandatory dictionary keys.
reset() returns State. step(Action) returns (State, float, bool, dict).
info includes result, correct, complete, invalid, reason, execution_cost,
execution_time, task_success and expected_tool. Reward is provisional;
Team 2 can inject its agreed reward function via reward_fn(info).
"""
from typing import TypedDict, Any, List, Dict
class State(TypedDict):
    task_id: int
    task_category: str
    task_progress: float
    available_tools: List[str]
    previous_outcomes: List[Dict[str, Any]]
    remaining_budget: float
    uncertainty: float
class RequiredAction(TypedDict):
    action_type: str

class Action(RequiredAction, total=False):
    tool_name: str
    input: Dict[str, Any]
class ToolResult(TypedDict):
    tool_name: str
    success: bool
    output: Any
    execution_time: float
    execution_cost: float
    confidence: float
    incomplete: bool
