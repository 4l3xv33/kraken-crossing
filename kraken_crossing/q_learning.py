"""Reusable tabular Q-learning helpers for Kraken Crossing."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

import kraken_crossing  # noqa: F401 - importing registers the environment


def train(
    episodes: int = 100_000,
    seed: int = 7,
    alpha: float = 0.10,
    gamma: float = 0.99,
) -> tuple[np.ndarray, np.ndarray]:
    """Train a Q-table and return it with per-episode rewards."""
    env = gym.make("KrakenCrossing-v0")
    env.action_space.seed(seed)
    rng = np.random.default_rng(seed)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = np.zeros(episodes)

    for episode in range(episodes):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        epsilon = 0.05 + 0.95 * np.exp(-0.00005 * episode)

        while True:
            if rng.random() < epsilon:
                action = env.action_space.sample()
            else:
                candidates = np.flatnonzero(q_table[state] == q_table[state].max())
                action = int(rng.choice(candidates))

            next_state, reward, terminated, truncated, _ = env.step(action)
            future = 0.0 if terminated else q_table[next_state].max()
            q_table[state, action] += alpha * (
                reward + gamma * future - q_table[state, action]
            )
            episode_rewards[episode] += reward
            state = next_state

            if terminated or truncated:
                break

    env.close()
    return q_table, episode_rewards


def evaluate(q_table: np.ndarray, episodes: int = 5_000, seed: int = 10_000) -> dict[str, float]:
    """Evaluate a greedy policy and summarize its outcomes."""
    env = gym.make("KrakenCrossing-v0")
    rng = np.random.default_rng(seed)
    counts = {"treasure": 0, "whirlpool": 0, "truncated": 0}
    turns = []
    kraken_defeats = 0
    fire_misses = 0

    for episode in range(episodes):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        for turn in range(1, 201):
            candidates = np.flatnonzero(q_table[state] == q_table[state].max())
            action = int(rng.choice(candidates))
            state, _, terminated, truncated, info = env.step(action)
            kraken_defeats += int(info["event"] == "kraken_defeated")
            fire_misses += int(info["event"] == "fire_miss")
            if terminated or truncated:
                outcome = info["event"] if terminated else "truncated"
                counts[outcome] += 1
                turns.append(turn)
                break

    env.close()
    return {
        "success_rate": counts["treasure"] / episodes,
        "whirlpool_rate": counts["whirlpool"] / episodes,
        "truncation_rate": counts["truncated"] / episodes,
        "kraken_defeat_rate": kraken_defeats / episodes,
        "average_fire_misses": fire_misses / episodes,
        "average_turns": float(np.mean(turns)),
    }
