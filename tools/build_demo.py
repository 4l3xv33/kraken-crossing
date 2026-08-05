"""Train a policy and build the dual-view README animation."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

import kraken_crossing  # noqa: F401
from kraken_crossing.q_learning import train


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "kraken-crossing-demo.gif"


def greedy_action(q_table: np.ndarray, state: int, rng: np.random.Generator) -> int:
    best = np.flatnonzero(q_table[state] == q_table[state].max())
    return int(rng.choice(best))


def successful_seed(q_table: np.ndarray, first_seed: int = 21) -> int:
    env = gym.make("KrakenCrossing-v0")
    try:
        for seed in range(first_seed, first_seed + 200):
            rng = np.random.default_rng(seed)
            state, _ = env.reset(seed=seed)
            for _ in range(200):
                action = greedy_action(q_table, state, rng)
                state, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    if info["event"] == "treasure":
                        return seed
                    break
    finally:
        env.close()
    raise RuntimeError("No successful demonstration seed found")


def panel(agent: np.ndarray, full: np.ndarray) -> Image.Image:
    left = Image.fromarray(agent).resize((240, 240), Image.Resampling.LANCZOS)
    right = Image.fromarray(full).resize((240, 240), Image.Resampling.LANCZOS)
    frame = Image.new("RGB", (480, 264), (2, 7, 18))
    frame.paste(left, (0, 24))
    frame.paste(right, (240, 24))
    draw = ImageDraw.Draw(frame)
    draw.text((46, 6), "WHAT THE AI SEES", fill=(151, 224, 245))
    draw.text((332, 6), "FULL MAP", fill=(151, 224, 245))
    return frame.quantize(colors=64, method=Image.Quantize.MEDIANCUT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30_000)
    args = parser.parse_args()

    q_table, _ = train(episodes=args.episodes, seed=7)
    seed = successful_seed(q_table)
    env = gym.make("KrakenCrossing-v0", render_mode="rgb_array")
    rng = np.random.default_rng(seed)
    state, _ = env.reset(seed=seed)
    frames = [panel(env.unwrapped.render_for_view("agent"), env.unwrapped.render_for_view("omniscient"))]

    for _ in range(200):
        action = greedy_action(q_table, state, rng)
        state, _, terminated, truncated, _ = env.step(action)
        agent_frames = env.unwrapped.render_transition_frames("agent")
        full_frames = env.unwrapped.render_transition_frames("omniscient")
        # Retain all effect frames and every second ordinary movement frame.
        stride = 3 if len(agent_frames) == 6 else 1
        frames.extend(panel(a, f) for a, f in zip(agent_frames[::stride], full_frames[::stride]))
        if terminated or truncated:
            break
    env.close()

    frames.extend([frames[-1]] * 14)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=75,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"Wrote {OUTPUT} with {len(frames)} frames using episode seed {seed}")


if __name__ == "__main__":
    main()
