"""Small smoke demo for the original Team 1 simulation environment."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from environment.environment import Environment

if __name__ == "__main__":
    env = Environment(seed=42)
    print(env.reset(category="multi_step"))
    for subtask in env.task["subtasks"]:
        state, reward, done, info = env.step({
            "action_type": "tool",
            "tool_name": subtask["tool_name"],
            "input": subtask["input"],
        })
        print(info)
        if done or not info["correct"]:
            break
    if not env.done:
        print(env.step({"action_type": "stop"}))
