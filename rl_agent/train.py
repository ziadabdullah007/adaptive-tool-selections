"""Training pipeline for the tabular Q-learning agent."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict

from environment.environment import Environment
from shared.constants import TASK_CATEGORIES
from .encoding import ACTIONS, action_to_dict, encode_state
from .q_learning import QLearningAgent
from .reward import compute_reward, cost_unaware_reward


def train(
    episodes: int = 5000,
    seed: int = 42,
    alpha: float = 0.2,
    gamma: float = 0.95,
    epsilon_start: float = 0.2,
    epsilon_min: float = 0.02,
    decay: float = 0.995,
    out: str = "results",
    reward_name: str = "standard",
    tool_config: Dict[str, Dict[str, float]] | None = None,
    progress_every: int = 500,
) -> tuple[QLearningAgent, list[Dict[str, float]]]:
    """Train on train-split tasks and write result artifacts."""
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    agent = QLearningAgent(
        action_count=len(ACTIONS),
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        decay=decay,
        seed=seed,
    )
    reward_fn = cost_unaware_reward if reward_name == "cost_unaware" else compute_reward
    log = []

    for episode in range(1, episodes + 1):
        category = TASK_CATEGORIES[rng.randrange(len(TASK_CATEGORIES))]
        episode_seed = seed * 100000 + episode
        env = Environment(seed=episode_seed, tool_config=tool_config, reward_fn=reward_fn)
        state = env.reset(category=category, split="train")
        retries_used = 0
        episode_return = 0.0
        episode_cost = 0.0
        episode_time = 0.0
        steps = 0

        while True:
            subtask = env.current_subtask()
            key = encode_state(state, subtask, retries_used)
            if subtask is None:
                action_index = ACTIONS.index("stop")
            else:
                action_index = agent.select_action(key, explore=True)
            action = action_to_dict(action_index, subtask["input"] if subtask else None)
            if action.get("action_type") == "retry":
                retries_used += 1
            elif action.get("action_type") == "tool":
                retries_used = 0
            next_state, reward, done, info = env.step(action)
            info["action_type"] = action["action_type"]
            reward = reward_fn(info)
            next_subtask = env.current_subtask()
            if next_subtask is None:
                retries_used = 0
            next_key = encode_state(next_state, next_subtask, retries_used)
            agent.update(key, action_index, reward, next_key, done)
            episode_return += reward
            episode_cost += float(info["execution_cost"])
            episode_time += float(info["execution_time"])
            steps += 1
            state = next_state
            if done:
                break
            if action.get("action_type") in ("clarify", "delegate"):
                continue

        success = bool(env.done and env.state["task_progress"] == 1.0)
        row = {"episode": episode, "return": episode_return, "success": float(success),
               "cost": episode_cost, "time": episode_time, "steps": steps,
               "epsilon": agent.epsilon}
        log.append(row)
        agent.decay_epsilon()
        if progress_every and episode % progress_every == 0:
            window = log[-progress_every:]
            average = sum(float(r["return"]) for r in window) / len(window)
            success_rate = sum(float(r["success"]) for r in window) / len(window)
            print(f"Episode {episode}: rolling_return={average:.2f} success={success_rate:.3f} epsilon={agent.epsilon:.3f}")

    agent.save(output / "q_table.json")
    with (output / "training_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["episode", "return", "success", "cost", "time", "steps", "epsilon"])
        writer.writeheader()
        writer.writerows(log)

    try:
        import matplotlib.pyplot as plt
        episodes_x = [row["episode"] for row in log]
        returns = [row["return"] for row in log]
        window = max(1, min(250, episodes // 20))
        rolling = [sum(returns[max(0, i-window+1):i+1]) / len(returns[max(0, i-window+1):i+1]) for i in range(len(returns))]
        plt.figure(figsize=(8, 4))
        plt.plot(episodes_x, rolling)
        plt.xlabel("Episode")
        plt.ylabel("Rolling average return")
        plt.tight_layout()
        plt.savefig(output / "learning_curve.png")
        plt.close()
    except ImportError:
        pass
    return agent, log


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tabular Q-learning")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", dest="epsilon_start", type=float, default=0.2)
    parser.add_argument("--epsilon-min", dest="epsilon_min", type=float, default=0.02)
    parser.add_argument("--decay", type=float, default=0.995)
    parser.add_argument("--out", default="results")
    parser.add_argument("--reward", choices=("standard", "cost_unaware"), default="standard")
    args = parser.parse_args()
    train(
        args.episodes, args.seed, args.alpha, args.gamma, args.epsilon_start,
        args.epsilon_min, args.decay, args.out, args.reward,
    )


if __name__ == "__main__":
    main()
