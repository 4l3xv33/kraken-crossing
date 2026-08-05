"""Behavioral tests for Kraken Crossing."""

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import kraken_crossing
from kraken_crossing import Action, KrakenCrossingEnv


def test_environment_passes_checker() -> None:
    env = KrakenCrossingEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_registered_environment_shape() -> None:
    env = gym.make("KrakenCrossing-v0")
    assert env.observation_space.n == 1024
    assert env.action_space.n == 10
    env.close()


def test_seed_reproduces_stochastic_transitions() -> None:
    first = KrakenCrossingEnv()
    second = KrakenCrossingEnv()
    actions = [Action.EAST, Action.SOUTH, Action.SOUTHEAST, Action.EAST] * 5
    first.reset(seed=42)
    second.reset(seed=42)

    first_results = [first.step(action)[:3] for action in actions]
    second_results = [second.step(action)[:3] for action in actions]

    assert first_results == second_results
    first.close()
    second.close()


def test_observation_tracks_kraken_condition_and_heading() -> None:
    env = KrakenCrossingEnv()
    before, _ = env.reset(seed=1)
    env.ship_position = (3, 0)
    env.heading = int(Action.NORTH)  # Starboard points east toward the Kraken.
    positioned_before = env._encode_observation()
    after, _, terminated, _, info = env.step(Action.FIRE_STARBOARD)

    assert before != positioned_before
    assert after == positioned_before + 8
    assert info["kraken_defeated"] is True
    assert info["event"] == "kraken_defeated"
    assert terminated is False


def test_broadside_cannon_hit_is_guaranteed() -> None:
    env = KrakenCrossingEnv()
    cases = [((3, 0), Action.NORTH, Action.FIRE_STARBOARD), ((0, 3), Action.EAST, Action.FIRE_STARBOARD)]

    for position, heading, fire_action in cases:
        env.reset(seed=1)
        env.ship_position = position
        env.heading = int(heading)
        _, _, _, _, info = env.step(fire_action)
        assert info["kraken_defeated"] is True


def test_unaligned_cannon_misses() -> None:
    env = KrakenCrossingEnv()
    env.reset(seed=1)
    env.ship_position = (0, 1)
    env.heading = int(Action.EAST)
    _, reward, _, _, info = env.step(Action.FIRE_PORT)

    assert info["kraken_defeated"] is False
    assert info["event"] == "fire_miss"
    assert reward == env.rewards.fire_miss


def test_east_attempt_has_five_uniform_outcomes() -> None:
    env = KrakenCrossingEnv()
    env.reset(seed=123)
    env.ship_position = (4, 4)
    counts: dict[tuple[int, int], int] = {}

    for _ in range(20_000):
        env.ship_position = (4, 4)
        env._move(Action.EAST)
        counts[env.ship_position] = counts.get(env.ship_position, 0) + 1

    expected_positions = {(3, 4), (3, 5), (4, 5), (5, 5), (5, 4)}
    assert set(counts) == expected_positions
    proportions = np.asarray([counts[position] / 20_000 for position in expected_positions])
    assert np.all(np.abs(proportions - 0.2) < 0.02)


def test_rgb_array_render() -> None:
    env = KrakenCrossingEnv(render_mode="rgb_array", cell_size=40)
    env.reset(seed=1)
    frame = env.render()

    assert frame is not None
    assert frame.shape == (320, 320, 3)
    assert frame.dtype == np.uint8
    frames = env.unwrapped.render_transition_frames()
    assert frames and frames[0].shape == frame.shape
    agent_frame = env.unwrapped.render_for_view("agent")
    full_frame = env.unwrapped.render_for_view("omniscient")
    assert not np.array_equal(agent_frame, full_frame)
    assert env.unwrapped.render_view == "agent"
    env.close()
