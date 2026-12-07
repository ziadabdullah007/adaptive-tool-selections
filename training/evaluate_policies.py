from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.evaluation.metrics import paired_bootstrap_ci
from app.rl.policy import TabularRLPolicy
from train_policies import ALGORITHMS, evaluate, generate_scenarios


MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Q-Learning and SARSA policies without retraining."
    )
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    scenarios = generate_scenarios(args.episodes, args.seed)
    evaluated = {}
    raw_results = {}

    for algorithm in ALGORITHMS:
        model_path = MODELS_DIR / f"{algorithm}_policy.json"
        policy = TabularRLPolicy.load(model_path)
        metrics, rows = evaluate(
            policy=policy,
            scenarios=scenarios,
            seed=args.seed + 20_000,
        )
        evaluated[algorithm] = metrics
        raw_results[algorithm] = rows

    significance = {
        "task_success_rate": paired_bootstrap_ci(
            raw_results["q_learning"], raw_results["sarsa"], "success"
        ),
        "average_cumulative_reward": paired_bootstrap_ci(
            raw_results["q_learning"], raw_results["sarsa"], "reward"
        ),
    }

    comparison = {
        "experiment": "Adaptive Tool Selection - Saved Policy Evaluation",
        "evaluation_episodes": args.episodes,
        "seed": args.seed,
        "evaluation_design": (
            "Both saved policies were evaluated on the same held-out "
            "synthetic scenarios using the same environment seed."
        ),
        "algorithms": evaluated,
        "paired_bootstrap_significance": significance,
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "saved_policy_evaluation.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (METRICS_DIR / "saved_policy_evaluation_details.json").write_text(
        json.dumps(raw_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(comparison, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
