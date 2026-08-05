"""Registration entry point for the Kraken Crossing environment."""

from gymnasium.envs.registration import register

from kraken_crossing.envs import Action, KrakenCrossingEnv, RewardSchedule

register(
    id="KrakenCrossing-v0",
    entry_point="kraken_crossing.envs:KrakenCrossingEnv",
    max_episode_steps=200,
)

__all__ = ["Action", "KrakenCrossingEnv", "RewardSchedule"]
