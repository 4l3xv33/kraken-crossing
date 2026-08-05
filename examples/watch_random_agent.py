"""Display a random Kraken Crossing episode in a Pygame window."""

import gymnasium as gym

import kraken_crossing  # noqa: F401 - importing registers the environment


env = gym.make("KrakenCrossing-v0", render_mode="human")
observation, info = env.reset(seed=7)

for _ in range(200):
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break

print(info)
env.close()
