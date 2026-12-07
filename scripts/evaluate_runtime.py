from __future__ import annotations
import json, random, csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from runtime.rl_training import TabularAgent, TOOLS, TASK_KINDS, CORRECT, COST, RELIABILITY


def evaluate_policy(agent, episodes=1000, seed=2026):
    rng = random.Random(seed)
    rows = []
    for _ in range(episodes):
        kind = rng.choice(TASK_KINDS)
        state = agent.state(kind)
        total_reward = total_cost = 0.0
        success = False
        selected = []
        for attempt in range(3):
            action = agent.act(state, explore=False)
            tool = TOOLS[action]
            selected.append(tool)
            matches = tool == CORRECT[kind]
            success = matches and rng.random() < RELIABILITY[tool]
            reward = (18 if success else -7 if matches else -12) - COST[tool] * 2
            total_reward += reward
            total_cost += COST[tool]
            if success: break
            state = agent.state(kind, tool, "medium" if attempt == 0 else "low")
        rows.append({"success": success, "reward": total_reward, "cost": total_cost, "tools": selected})
    return {"episodes": episodes,
            "task_success_rate": sum(r["success"] for r in rows) / episodes,
            "average_cumulative_reward": sum(r["reward"] for r in rows) / episodes,
            "average_tool_cost": sum(r["cost"] for r in rows) / episodes,
            "average_tool_calls": sum(len(r["tools"]) for r in rows) / episodes}


def evaluate_random(episodes=1000, seed=2026):
    rng = random.Random(seed)
    rows = []
    for _ in range(episodes):
        kind = rng.choice(TASK_KINDS); total_reward = total_cost = 0.0; success = False; calls = 0
        for _attempt in range(3):
            tool = rng.choice(TOOLS); calls += 1
            matches = tool == CORRECT[kind]
            success = matches and rng.random() < RELIABILITY[tool]
            total_reward += (18 if success else -7 if matches else -12) - COST[tool] * 2
            total_cost += COST[tool]
            if success: break
        rows.append((success, total_reward, total_cost, calls))
    return {"episodes": episodes, "task_success_rate": sum(x[0] for x in rows) / episodes,
            "average_cumulative_reward": sum(x[1] for x in rows) / episodes,
            "average_tool_cost": sum(x[2] for x in rows) / episodes,
            "average_tool_calls": sum(x[3] for x in rows) / episodes}


def main():
    models = ROOT / "artifacts" / "models"
    out = ROOT / "artifacts" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    comparison = {name: evaluate_policy(TabularAgent.load(models / f"{name}_policy.json"))
                  for name in ("q_learning", "sarsa")}
    comparison["random_baseline"] = evaluate_random()
    (out / "algorithm_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    with (out / "algorithm_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["algorithm", "episodes", "task_success_rate", "average_cumulative_reward", "average_tool_cost", "average_tool_calls"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for name, metrics in comparison.items(): writer.writerow({"algorithm": name, **metrics})
    print(json.dumps(comparison, indent=2))

if __name__ == "__main__": main()
