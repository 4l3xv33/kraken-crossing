"""Train a tabular Q-learning policy for Kraken Crossing."""

from __future__ import annotations

import argparse

from kraken_crossing.q_learning import evaluate, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100_000)
    args = parser.parse_args()

    q_table, rewards = train(episodes=args.episodes)
    metrics = evaluate(q_table)
    print(f"Final 1,000-episode mean reward: {rewards[-1000:].mean():.3f}")
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")


if __name__ == "__main__":
    main()
