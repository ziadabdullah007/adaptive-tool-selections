import argparse
from runtime.rl_training import train_both

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Q-Learning and SARSA tool-selection policies")
    parser.add_argument("--episodes", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    print(train_both(args.out, args.episodes, args.seed))
