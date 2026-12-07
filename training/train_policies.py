
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.rl.policy import TabularRLPolicy
from app.rl.environment import ToolSelectionEnvironment


# ============================================================
# 1. PROJECT PATHS
# ============================================================

MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. TRAINING CONFIGURATION
# ============================================================

DEFAULT_EPISODES = 20_000
DEFAULT_EVAL_EPISODES = 2_000

SEED = 42

ALGORITHMS = (
    "q_learning",
    "sarsa",
)

INTENTS = (
    "calculation",
    "language",
    "csv",
    "document",
    "web",
    "general",
)

COMPLEXITIES = (
    "simple",
    "normal",
    "complex",
)


# ============================================================
# 3. SCENARIO GENERATION
# ============================================================

def generate_scenarios(
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """
    Generate reproducible synthetic task scenarios.

    Each scenario contains:
    - intent
    - complexity
    - file availability
    - number of remaining subtasks

    The same generated scenarios are used to train
    and evaluate both algorithms where appropriate.
    """

    rng = random.Random(seed)

    scenarios = []

    for _ in range(count):

        intent = rng.choice(INTENTS)
        complexity = rng.choice(COMPLEXITIES)

        remaining = rng.randint(1, 3)

        if intent == "csv":
            has_csv = True
            has_document = False

        elif intent == "document":
            has_csv = False
            has_document = True

        elif intent == "general":
            has_csv = rng.choice([True, False])
            has_document = rng.choice([True, False])

        else:
            has_csv = False
            has_document = False

        scenarios.append({
            "intent": intent,
            "complexity": complexity,
            "has_csv": has_csv,
            "has_document": has_document,
            "remaining": remaining,
        })

    return scenarios


# ============================================================
# 4. METRICS AGGREGATION
# ============================================================

def calculate_metrics(
    results: list[dict[str, Any]],
) -> dict[str, Any]:

    if not results:
        return {}

    total_tasks = len(results)

    successful_tasks = sum(
        result["task_success"]
        for result in results
    )

    total_tool_calls = sum(
        result["tool_calls"]
        for result in results
    )

    total_llm_calls = sum(
        result["llm_calls"]
        for result in results
    )

    total_successful_calls = sum(
        result["successful_calls"]
        for result in results
    )

    total_completed_subtasks = sum(
        result["completed_subtasks"]
        for result in results
    )

    total_expected_subtasks = sum(
        result["initial_subtasks"]
        for result in results
    )

    return {
        "total_tasks": total_tasks,

        "task_success_rate": round(
            successful_tasks / total_tasks,
            4,
        ),

        "average_cumulative_reward": round(
            statistics.mean(
                result["total_reward"]
                for result in results
            ),
            4,
        ),

        "average_tool_cost": round(
            statistics.mean(
                result["total_tool_cost"]
                for result in results
            ),
            4,
        ),

        "llm_usage_rate": round(
            total_llm_calls / total_tool_calls
            if total_tool_calls
            else 0.0,
            4,
        ),

        "tasks_using_llm_rate": round(
            sum(result["llm_calls"] > 0 for result in results)
            / total_tasks,
            4,
        ),

        "average_tool_calls": round(
            statistics.mean(
                result["tool_calls"]
                for result in results
            ),
            4,
        ),

        "average_llm_calls": round(
            statistics.mean(
                result["llm_calls"]
                for result in results
            ),
            4,
        ),

        "tool_execution_success_rate": round(
            total_successful_calls / total_tool_calls
            if total_tool_calls
            else 0.0,
            4,
        ),

        "subtask_completion_rate": round(
            total_completed_subtasks / total_expected_subtasks
            if total_expected_subtasks
            else 0.0,
            4,
        ),

        "early_stop_rate": round(
            sum(result["stopped_early"] for result in results)
            / total_tasks,
            4,
        ),
    }


# ============================================================
# 5. TRAIN ONE ALGORITHM
# ============================================================

def train_one(
    algorithm: str,
    scenarios: list[dict[str, Any]],
    seed: int,
    report_every: int = 1000,
) -> tuple[TabularRLPolicy, list[dict[str, Any]]]:

    print("\n" + "=" * 65)
    print(f"Training algorithm: {algorithm.upper()}")
    print("=" * 65)

    policy = TabularRLPolicy(
        algorithm=algorithm,
        alpha=0.18,
        gamma=0.92,
        epsilon=0.90,
        epsilon_min=0.03,
        decay=0.9995,
        seed=seed,
    )

    environment = ToolSelectionEnvironment(
        seed=seed + 1000,
        cost_weight=1.0,
    )

    training_history = []

    total_episodes = len(scenarios)

    for episode_index, scenario in enumerate(
        scenarios,
        start=1,
    ):

        result = environment.episode(
            policy=policy,
            intent=scenario["intent"],
            has_csv=scenario["has_csv"],
            has_document=scenario["has_document"],
            remaining=scenario["remaining"],
            complexity=scenario["complexity"],
            train=True,
        )

        training_history.append({
            "episode": episode_index,
            "task_success": result["task_success"],
            "total_reward": result["total_reward"],
            "total_tool_cost": result["total_tool_cost"],
            "tool_calls": result["tool_calls"],
            "llm_calls": result["llm_calls"],
            "epsilon": round(policy.epsilon, 5),
        })

        if (
            episode_index % report_every == 0
            or episode_index == total_episodes
        ):

            recent = training_history[-report_every:]

            success_rate = sum(
                item["task_success"]
                for item in recent
            ) / len(recent)

            average_reward = statistics.mean(
                item["total_reward"]
                for item in recent
            )

            average_cost = statistics.mean(
                item["total_tool_cost"]
                for item in recent
            )

            print(
                f"Episode {episode_index:>6}/{total_episodes} | "
                f"Success: {success_rate:.2%} | "
                f"Reward: {average_reward:.3f} | "
                f"Cost: {average_cost:.3f} | "
                f"Epsilon: {policy.epsilon:.4f}"
            )

    return policy, training_history


# ============================================================
# 6. EVALUATE A TRAINED POLICY
# ============================================================

def evaluate(
    policy: TabularRLPolicy,
    scenarios: list[dict[str, Any]],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Evaluate without exploration and without updating
    the policy.

    No epsilon decay and no Q-table updates happen here.
    """

    print(
        f"\nEvaluating {policy.algorithm.upper()} "
        f"on {len(scenarios)} held-out scenarios..."
    )

    environment = ToolSelectionEnvironment(
        seed=seed,
        cost_weight=1.0,
    )

    results = []

    for scenario in scenarios:

        result = environment.episode(
            policy=policy,
            intent=scenario["intent"],
            has_csv=scenario["has_csv"],
            has_document=scenario["has_document"],
            remaining=scenario["remaining"],
            complexity=scenario["complexity"],
            train=False,
        )

        results.append({
            **result,
            "scenario": scenario,
        })

    metrics = calculate_metrics(results)

    print("\nEvaluation Results")
    print("-" * 45)

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    return metrics, results


# ============================================================
# 7. SAVE JSON RESULTS
# ============================================================

def save_json(
    path: Path,
    data: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Saved: {path}")


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main(
    episodes: int = DEFAULT_EPISODES,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    seed: int = SEED,
) -> None:

    print("\n" + "#" * 65)
    print("ADAPTIVE TOOL SELECTION - RL TRAINING")
    print("#" * 65)

    print(f"Training episodes: {episodes}")
    print(f"Evaluation episodes: {eval_episodes}")
    print(f"Random seed: {seed}")

    # --------------------------------------------------------
    # Generate shared training and evaluation scenarios
    # --------------------------------------------------------

    training_scenarios = generate_scenarios(
        count=episodes,
        seed=seed,
    )

    evaluation_scenarios = generate_scenarios(
        count=eval_episodes,
        seed=seed + 10_000,
    )

    all_results = {}
    training_histories = {}

    # --------------------------------------------------------
    # Train and evaluate both algorithms
    # --------------------------------------------------------

    for algorithm_index, algorithm in enumerate(ALGORITHMS):

        algorithm_seed = seed + algorithm_index

        policy, history = train_one(
            algorithm=algorithm,
            scenarios=training_scenarios,
            seed=algorithm_seed,
        )

        training_histories[algorithm] = history

        # Save trained policy
        model_path = (
            MODELS_DIR / f"{algorithm}_policy.json"
        )

        policy.save(model_path)

        # Evaluate on the same held-out scenarios
        evaluation_metrics, evaluation_results = evaluate(
            policy=policy,
            scenarios=evaluation_scenarios,
            seed=seed + 20_000,
        )

        all_results[algorithm] = {
            "evaluation_metrics": evaluation_metrics,
            "evaluation_results": evaluation_results,
        }

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    save_json(
        METRICS_DIR / "training_history.json",
        training_histories,
    )

    # --------------------------------------------------------
    # Save evaluation metrics
    # --------------------------------------------------------

    comparison = {
        "experiment": "Adaptive Tool Selection",
        "seed": seed,
        "training_episodes": episodes,
        "evaluation_episodes": eval_episodes,
        "training_scenario_seed": seed,
        "evaluation_scenario_seed": seed + 10_000,
        "algorithms": {},
    }

    for algorithm in ALGORITHMS:

        comparison["algorithms"][algorithm] = (
            all_results[algorithm]["evaluation_metrics"]
        )

    save_json(
        METRICS_DIR / "evaluation_comparison.json",
        comparison,
    )

    # --------------------------------------------------------
    # Save detailed evaluation results
    # --------------------------------------------------------

    detailed_results = {}

    for algorithm in ALGORITHMS:

        detailed_results[algorithm] = (
            all_results[algorithm]["evaluation_results"]
        )

    save_json(
        METRICS_DIR / "evaluation_details.json",
        detailed_results,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TRAINING AND EVALUATION COMPLETED")
    print("=" * 65)

    for algorithm in ALGORITHMS:

        metrics = all_results[algorithm]["evaluation_metrics"]

        print(f"\n{algorithm.upper()}")

        print(
            f"Task Success Rate: "
            f"{metrics['task_success_rate']:.2%}"
        )

        print(
            f"Average Reward: "
            f"{metrics['average_cumulative_reward']:.4f}"
        )

        print(
            f"Average Tool Cost: "
            f"{metrics['average_tool_cost']:.4f}"
        )

        print(
            f"LLM Usage Rate: "
            f"{metrics['llm_usage_rate']:.2%}"
        )

        print(
            f"Average Tool Calls: "
            f"{metrics['average_tool_calls']:.3f}"
        )

    print("\nGenerated files:")
    print(f"- {MODELS_DIR}")
    print(f"- {METRICS_DIR}")

    print("\nAll done.")


# ============================================================
# 9. COMMAND LINE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train and evaluate RL tool-selection policies."
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Number of training episodes.",
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=DEFAULT_EVAL_EPISODES,
        help="Number of held-out evaluation episodes.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed.",
    )

    args = parser.parse_args()

    main(
        episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )
