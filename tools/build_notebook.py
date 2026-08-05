"""Rebuild the checked-in teaching notebook."""

from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.splitlines(keepends=True),
    }


cells = [
    md("""# Kraken Crossing: tabular Q-learning in the dark

This notebook is both a Q-learning primer and a playable laboratory. The environment logic lives in ordinary Python files under `kraken_crossing/`; here we inspect its exact state, train its Q-table, and watch the same episode from two perspectives."""),
    code("""import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

import kraken_crossing
from kraken_crossing.q_learning import evaluate, train"""),
    md("""## Map legend

| Symbol | Meaning |
| --- | --- |
| `S` | Starting water |
| `.` | Open water |
| `W` | Hidden whirlpool; entering it ends the episode |
| `K` | Kraken; blocks its tile until defeated |
| `T` | Hidden treasure; reaching it wins the episode |

The full map shown later is for **human awareness only**. It is never included in the state supplied to Q-learning."""),
    md("""## What the AI can know

The night is mechanically important. The ship **cannot see adjacent tiles**, so nearby whirlpools, the Kraken, and the treasure are absent from its observation. A state contains only:

1. the ship's position (64 possibilities),
2. whether the Kraken is alive or defeated (2), and
3. the ship's heading (8).

That makes `64 x 2 x 8 = 1,024` states. Heading must be included because port and starboard cannon fire depend on it. The ten actions are eight movement attempts plus `FIRE_PORT` and `FIRE_STARBOARD`.

Movement is highly uncertain: the actual direction is chosen uniformly from the attempted direction and the two directions on either side. The ship then faces the direction it actually travelled. A broadside travels 90 degrees from that heading and is guaranteed to hit if the Kraken lies anywhere along that exact ray."""),
    code("""env = gym.make("KrakenCrossing-v0", render_mode="rgb_array")
state, info = env.reset(seed=7)

print("State:", state)
print("Decoded (position, Kraken defeated, heading):", env.unwrapped.decode_observation(state))
print("Number of states:", env.observation_space.n)
print("Number of actions:", env.action_space.n)
print("Actions:", {action.value: action.name for action in kraken_crossing.Action})

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
agent_image = axes[0].imshow(env.unwrapped.render_for_view("agent"))
full_image = axes[1].imshow(env.unwrapped.render_for_view("omniscient"))
axes[0].set_title("What the AI can see")
axes[1].set_title("Full map (human observer)")
for axis in axes:
    axis.axis("off")
game_display = display(fig, display_id=True)
plt.close(fig)"""),
    md("""## Display one complete transition

`step()` resolves the RL transition immediately. `render_transition_frames(view)` supplies its visual frames afterward. Both panels below depict the **same state transition**: only their visibility rules differ."""),
    code("""def play_transition(environment, agent_artist, full_artist, display_handle, figure, delay=0.06):
    agent_frames = environment.unwrapped.render_transition_frames("agent")
    full_frames = environment.unwrapped.render_transition_frames("omniscient")
    for agent_frame, full_frame in zip(agent_frames, full_frames):
        agent_artist.set_data(agent_frame)
        full_artist.set_data(full_frame)
        display_handle.update(figure)
        time.sleep(delay)


# Face north from the Kraken's row; starboard now points east at the Kraken.
env.unwrapped.ship_position = (3, 0)
env.unwrapped.heading = int(kraken_crossing.Action.NORTH)
before = env.unwrapped._encode_observation()
after, reward, terminated, truncated, info = env.step(kraken_crossing.Action.FIRE_STARBOARD)
play_transition(env, agent_image, full_image, game_display, fig)

print("Before:", before, env.unwrapped.decode_observation(before))
print("After: ", after, env.unwrapped.decode_observation(after))
print("Event: ", info["event"])"""),
    md("""## Q-learning hyperparameters

- **Alpha (`0.10`)** is the learning rate: how strongly one new experience changes an existing Q-value.
- **Gamma (`0.99`)** is the discount factor: how strongly future rewards matter compared with immediate rewards.
- **Epsilon** controls exploration. It begins at `1.0` and decays toward `0.05` according to `0.05 + 0.95 * exp(-0.00005 * episode)`.

After each action, the selected table entry is updated:

`Q(s,a) <- Q(s,a) + alpha * [reward + gamma * max Q(next_state, next_action) - Q(s,a)]`

Training renders nothing because drawing thousands of episodes would dominate the runtime."""),
    code("""TRAINING_EPISODES = 50_000
TRAINING_SEED = 7
ALPHA = 0.10
GAMMA = 0.99

q_table, episode_rewards = train(
    episodes=TRAINING_EPISODES,
    seed=TRAINING_SEED,
    alpha=ALPHA,
    gamma=GAMMA,
)
metrics = evaluate(q_table, episodes=2_000, seed=10_000)
metrics"""),
    code("""window = 500
rolling_reward = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(np.arange(window - 1, len(episode_rewards)), rolling_reward)
ax.set(title=f"Training reward ({window}-episode rolling average)", xlabel="Episode", ylabel="Reward")
ax.grid(alpha=0.25)
plt.show()"""),
    md("""## Watch the trained policy from both perspectives

The left panel preserves the darkness-limited experience. The right panel lets us see the ship skirt whirlpools and approach the Kraken and treasure. The policy receives neither image; it acts only on the 1,024-state discrete observation.

For reproducibility, this run uses training seed `7`, evaluation seed `10,000`, and a separately seeded demonstration episode."""),
    code("""watch_env = gym.make("KrakenCrossing-v0", render_mode="rgb_array")
watch_rng = np.random.default_rng(21)
state, info = watch_env.reset(seed=21)

watch_fig, watch_axes = plt.subplots(1, 2, figsize=(12, 6))
watch_agent = watch_axes[0].imshow(watch_env.unwrapped.render_for_view("agent"))
watch_full = watch_axes[1].imshow(watch_env.unwrapped.render_for_view("omniscient"))
watch_axes[0].set_title("What the AI can see")
watch_axes[1].set_title("Full map (human observer)")
for axis in watch_axes:
    axis.axis("off")
watch_display = display(watch_fig, display_id=True)
plt.close(watch_fig)

for turn in range(1, 201):
    best = np.flatnonzero(q_table[state] == q_table[state].max())
    action = int(watch_rng.choice(best))
    state, reward, terminated, truncated, info = watch_env.step(action)
    play_transition(watch_env, watch_agent, watch_full, watch_display, watch_fig)
    if terminated or truncated:
        print(f"Finished after {turn} turns: {info['event']}")
        break

watch_env.close()
env.close()"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Kraken Crossing", "language": "python", "name": "kraken-crossing-env"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

path = Path(__file__).resolve().parents[1] / "notebooks" / "kraken_crossing_q_learning.ipynb"
path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
