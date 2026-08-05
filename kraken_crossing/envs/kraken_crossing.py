"""A dark, stochastic pirate navigation environment for tabular Q-learning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from kraken_crossing.maps import DEFAULT_MAP


class Action(IntEnum):
    NORTH = 0
    NORTHEAST = 1
    EAST = 2
    SOUTHEAST = 3
    SOUTH = 4
    SOUTHWEST = 5
    WEST = 6
    NORTHWEST = 7
    FIRE_PORT = 8
    FIRE_STARBOARD = 9


MOVEMENT_DELTAS = np.asarray(
    [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)],
    dtype=np.int64,
)
MOVEMENT_OFFSETS = np.asarray([-2, -1, 0, 1, 2], dtype=np.int64)
MOVEMENT_PROBABILITIES = np.full(5, 0.2, dtype=np.float64)


@dataclass(frozen=True)
class RewardSchedule:
    treasure: float = 10.0
    whirlpool: float = -10.0
    kraken_collision: float = -5.0
    step: float = -0.01
    fire_hit: float = -0.01
    fire_miss: float = -0.25


class KrakenCrossingEnv(gym.Env[int, int]):
    """Find treasure in darkness while stochastic currents push the ship.

    The discrete observation contains position, whether the Kraken has been
    defeated, and the ship's heading. The surrounding tiles are deliberately
    absent from the observation: darkness prevents the ship from seeing even
    adjacent hazards. Port and starboard cannons fire at right angles to the
    current heading and hit the first Kraken anywhere along that ray.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 12}

    def __init__(
        self,
        desc: Sequence[str] | None = None,
        render_mode: str | None = None,
        reward_schedule: RewardSchedule | None = None,
        cell_size: int = 80,
        render_view: str = "agent",
    ) -> None:
        self.desc = np.asarray([list(row) for row in (desc or DEFAULT_MAP)], dtype="<U1")
        self._validate_map()
        if render_mode not in self.metadata["render_modes"] and render_mode is not None:
            raise ValueError(f"Unsupported render mode: {render_mode!r}")
        if render_view not in {"agent", "omniscient"}:
            raise ValueError("render_view must be 'agent' or 'omniscient'")

        self.render_mode = render_mode
        self.render_view = render_view
        self.rewards = reward_schedule or RewardSchedule()
        self.cell_size = int(cell_size)
        if self.cell_size < 32:
            raise ValueError("cell_size must be at least 32 pixels")

        self.n_rows, self.n_cols = self.desc.shape
        self.n_positions = self.n_rows * self.n_cols
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Discrete(self.n_positions * 2 * 8)
        self.start_position = self._only_position("S")
        self.treasure_position = self._only_position("T")
        self.kraken_position = self._only_position("K")

        self.ship_position = self.start_position
        self.heading = int(Action.EAST)
        self.kraken_defeated = False
        self._last_event = "reset"
        self._last_transition: dict[str, Any] = {}
        self._window: Any | None = None
        self._clock: Any | None = None
        self._sprites: dict[str, list[Any]] | None = None

    def _validate_map(self) -> None:
        if self.desc.ndim != 2 or 0 in self.desc.shape:
            raise ValueError("desc must be a non-empty rectangular map")
        unknown = set(np.unique(self.desc)) - {"S", ".", "W", "K", "T"}
        if unknown:
            raise ValueError(f"Unknown map symbols: {sorted(unknown)}")
        for symbol, name in (("S", "start"), ("K", "Kraken"), ("T", "treasure")):
            count = int(np.count_nonzero(self.desc == symbol))
            if count != 1:
                raise ValueError(f"Map must contain exactly one {name} ({symbol}); found {count}")

    def _only_position(self, symbol: str) -> tuple[int, int]:
        row, col = np.argwhere(self.desc == symbol)[0]
        return int(row), int(col)

    def _encode_observation(self) -> int:
        row, col = self.ship_position
        position = row * self.n_cols + col
        return int((position * 2 + self.kraken_defeated) * 8 + self.heading)

    def decode_observation(self, observation: int) -> tuple[tuple[int, int], bool, int]:
        """Return ``(position, Kraken defeated, heading)`` for an observation."""
        if not self.observation_space.contains(observation):
            raise ValueError(f"Invalid observation: {observation}")
        condition, heading = divmod(int(observation), 8)
        position, defeated = divmod(condition, 2)
        return divmod(position, self.n_cols), bool(defeated), heading

    def _get_info(self, **extra: Any) -> dict[str, Any]:
        return {
            "ship_position": self.ship_position,
            "heading": self.heading,
            "heading_name": Action(self.heading).name,
            "kraken_defeated": self.kraken_defeated,
            "event": self._last_event,
            **extra,
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        del options
        self.ship_position = self.start_position
        self.heading = int(Action.EAST)
        self.kraken_defeated = False
        self._last_event = "reset"
        self._last_transition = {"event": "reset", "start": self.ship_position, "end": self.ship_position}
        if self.render_mode == "human":
            self._play_human(self.render_transition_frames())
        return self._encode_observation(), self._get_info()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        start = self.ship_position
        heading_before = self.heading
        kraken_before = self.kraken_defeated
        if int(action) in (Action.FIRE_PORT, Action.FIRE_STARBOARD):
            reward, terminated = self._fire(int(action))
        else:
            reward, terminated = self._move(int(action))
        self._last_transition.update(
            start=start,
            end=self.ship_position,
            heading_before=heading_before,
            heading_after=self.heading,
            kraken_before=kraken_before,
            kraken_after=self.kraken_defeated,
        )
        if self.render_mode == "human":
            self._play_human(self.render_transition_frames())
        return self._encode_observation(), float(reward), terminated, False, self._get_info()

    def _move(self, attempted_action: int) -> tuple[float, bool]:
        actual = int(self.np_random.choice((attempted_action + MOVEMENT_OFFSETS) % 8, p=MOVEMENT_PROBABILITIES))
        delta = MOVEMENT_DELTAS[actual]
        candidate = self.ship_position[0] + int(delta[0]), self.ship_position[1] + int(delta[1])
        if not (0 <= candidate[0] < self.n_rows and 0 <= candidate[1] < self.n_cols):
            candidate = self.ship_position
        else:
            self.heading = actual

        if candidate == self.kraken_position and not self.kraken_defeated:
            self._last_event = "kraken_collision"
            self._last_transition = {"event": self._last_event, "actual_action": actual, "collision": candidate}
            return self.rewards.kraken_collision, False

        self.ship_position = candidate
        tile = self.desc[candidate]
        if tile == "W":
            self._last_event = "whirlpool"
            reward, terminated = self.rewards.whirlpool, True
        elif tile == "T":
            self._last_event = "treasure"
            reward, terminated = self.rewards.treasure, True
        else:
            self._last_event = "move"
            reward, terminated = self.rewards.step, False
        self._last_transition = {"event": self._last_event, "actual_action": actual}
        return reward, terminated

    def _ray(self, direction: int) -> list[tuple[int, int]]:
        delta = MOVEMENT_DELTAS[direction]
        row, col = self.ship_position
        cells = []
        while True:
            row += int(delta[0])
            col += int(delta[1])
            if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
                return cells
            cells.append((row, col))

    def _fire(self, action: int) -> tuple[float, bool]:
        side = "port" if action == Action.FIRE_PORT else "starboard"
        direction = (self.heading + (-2 if side == "port" else 2)) % 8
        path = self._ray(direction)
        hit = not self.kraken_defeated and self.kraken_position in path
        if hit:
            path = path[: path.index(self.kraken_position) + 1]
            self.kraken_defeated = True
            self._last_event = "kraken_defeated"
            reward = self.rewards.fire_hit
        else:
            self._last_event = "fire_miss"
            reward = self.rewards.fire_miss
        self._last_transition = {
            "event": self._last_event,
            "fire_side": side,
            "fire_direction": direction,
            "fire_path": path,
        }
        return reward, False

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        frame = self._render_scene()
        if self.render_mode == "human":
            self._play_human([frame])
            return None
        return frame

    def render_for_view(self, render_view: str) -> np.ndarray:
        """Render the current state from the agent or omniscient viewpoint."""
        if render_view not in {"agent", "omniscient"}:
            raise ValueError("render_view must be 'agent' or 'omniscient'")
        previous = self.render_view
        try:
            self.render_view = render_view
            return self._render_scene()
        finally:
            self.render_view = previous

    def render_transition_frames(self, render_view: str | None = None) -> list[np.ndarray]:
        """Return the latest transition from either available viewpoint."""
        if render_view is None:
            return self._render_transition_frames()
        if render_view not in {"agent", "omniscient"}:
            raise ValueError("render_view must be 'agent' or 'omniscient'")
        previous = self.render_view
        try:
            self.render_view = render_view
            return self._render_transition_frames()
        finally:
            self.render_view = previous

    def _render_transition_frames(self) -> list[np.ndarray]:
        """Return animation frames for the most recent ``reset`` or ``step``."""
        event = self._last_transition.get("event", "reset")
        start = self._last_transition.get("start", self.ship_position)
        end = self._last_transition.get("end", self.ship_position)
        before_heading = self._last_transition.get("heading_before", self.heading)
        after_heading = self._last_transition.get("heading_after", self.heading)
        if event in {"move", "whirlpool", "treasure", "kraken_collision"}:
            frames = []
            target = self._last_transition.get("collision", end)
            for i in range(1, 7):
                t = i / 6
                pixel = self._interpolated_center(start, target, t)
                revealed = {target} if event == "kraken_collision" else None
                frames.append(self._render_scene(ship_pixel=pixel, ship_heading=after_heading, animation_index=i, reveal=revealed))
            if event == "kraken_collision":
                for i in range(1, 5):
                    pixel = self._interpolated_center(target, start, i / 4)
                    frames.append(self._render_scene(ship_pixel=pixel, ship_heading=after_heading, animation_index=i, reveal={target}))
            if event == "whirlpool":
                for i in range(7):
                    frames.append(self._render_scene(ship_scale=max(0.05, 1 - i / 7), animation_index=i))
            return frames
        if event in {"fire_miss", "kraken_defeated"}:
            path = self._last_transition.get("fire_path", [])
            frames = [self._render_scene(muzzle=self._last_transition.get("fire_side")) for _ in range(2)]
            points = [self._cell_center(*cell) for cell in path]
            for point in points:
                frames.append(self._render_scene(cannonball=point, reveal=set(path)))
            if event == "fire_miss":
                endpoint = points[-1] if points else self._cell_center(*self.ship_position)
                frames.extend(self._render_scene(splash=endpoint) for _ in range(3))
            else:
                frames.extend(self._render_scene(kraken_death=i, reveal={self.kraken_position}) for i in range(8))
            return frames
        return [self._render_scene(ship_heading=before_heading)]

    def _interpolated_center(self, start: tuple[int, int], end: tuple[int, int], t: float) -> tuple[int, int]:
        a, b = self._cell_center(*start), self._cell_center(*end)
        return round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t)

    def _load_sprites(self, pygame: Any) -> None:
        if self._sprites is not None:
            return
        root = Path(__file__).resolve().parents[1] / "assets" / "runtime"
        self._sprites = {}
        for key, filename in {
            "ship": "ship_idle.png", "kraken": "kraken_idle.png",
            "kraken_defeat": "kraken_defeat.png", "whirlpool": "whirlpool.png",
            "treasure": "treasure.png",
        }.items():
            image = pygame.image.load(str(root / filename))
            frame_size = image.get_height()
            self._sprites[key] = [image.subsurface((i * frame_size, 0, frame_size, frame_size)).copy() for i in range(8)]
        self._sprites["ocean"] = [pygame.image.load(str(root / "ocean.png"))]

    def _render_scene(
        self, *, ship_pixel=None, ship_heading=None, ship_scale=1.0, animation_index=0,
        cannonball=None, muzzle=None, splash=None, reveal: set[tuple[int, int]] | None = None,
        kraken_death: int | None = None,
    ) -> np.ndarray:
        try:
            import pygame
        except ImportError as error:
            raise gym.error.DependencyNotInstalled('Pygame is required; install "gymnasium[toy-text]".') from error
        self._load_sprites(pygame)
        assert self._sprites is not None
        width, height = self.n_cols * self.cell_size, self.n_rows * self.cell_size
        canvas = pygame.Surface((width, height), pygame.SRCALPHA)
        ocean = pygame.transform.smoothscale(self._sprites["ocean"][0], (width, height))
        canvas.blit(ocean, (0, 0))
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                rect = pygame.Rect(col * self.cell_size, row * self.cell_size, self.cell_size, self.cell_size)
                pygame.draw.rect(canvas, (33, 99, 126, 75), rect, max(1, self.cell_size // 45))

        visible = set(reveal or ())
        visible.add(self.ship_position)
        omniscient = self.render_view == "omniscient"
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                pos, tile = (row, col), self.desc[row, col]
                if not omniscient and pos not in visible:
                    continue
                if tile == "W":
                    self._blit_sprite(pygame, canvas, self._sprites["whirlpool"][animation_index % 8], pos, 0.92)
                elif tile == "K" and (not self.kraken_defeated or kraken_death is not None):
                    key = "kraken_defeat" if kraken_death is not None else "kraken"
                    index = kraken_death if kraken_death is not None else animation_index % 8
                    self._blit_sprite(pygame, canvas, self._sprites[key][index], pos, 0.96)
                elif tile == "T":
                    self._blit_sprite(pygame, canvas, self._sprites["treasure"][animation_index % 8], pos, 0.78)

        if self.render_view == "agent":
            fog = pygame.Surface((width, height), pygame.SRCALPHA)
            fog.fill((0, 2, 12, 238))
            for pos in visible:
                pygame.draw.circle(fog, (0, 0, 0, 0), self._cell_center(*pos), int(self.cell_size * 0.47))
            canvas.blit(fog, (0, 0))

        heading = self.heading if ship_heading is None else ship_heading
        ship = self._sprites["ship"][animation_index % 8]
        size = max(2, round(self.cell_size * 0.88 * ship_scale))
        ship = pygame.transform.smoothscale(ship, (size, size))
        ship = pygame.transform.rotozoom(ship, -heading * 45, 1)
        center = ship_pixel or self._cell_center(*self.ship_position)
        canvas.blit(ship, ship.get_rect(center=center))
        if muzzle:
            direction = (heading + (-2 if muzzle == "port" else 2)) % 8
            delta = MOVEMENT_DELTAS[direction]
            point = (center[0] + int(delta[1]) * self.cell_size // 3, center[1] + int(delta[0]) * self.cell_size // 3)
            pygame.draw.circle(canvas, (255, 242, 170), point, self.cell_size // 9)
            pygame.draw.circle(canvas, (255, 118, 30), point, self.cell_size // 6, 3)
        if cannonball:
            pygame.draw.circle(canvas, (245, 237, 210), cannonball, max(4, self.cell_size // 12))
            pygame.draw.circle(canvas, (255, 145, 50), cannonball, max(6, self.cell_size // 9), 2)
        if splash:
            pygame.draw.circle(canvas, (126, 225, 255), splash, self.cell_size // 5, max(2, self.cell_size // 22))
            pygame.draw.circle(canvas, (215, 250, 255), splash, self.cell_size // 9, 2)
        pixels = pygame.surfarray.array3d(canvas)
        return np.transpose(pixels[:, :, :3], (1, 0, 2)).astype(np.uint8)

    def _blit_sprite(self, pygame: Any, canvas: Any, sprite: Any, pos: tuple[int, int], scale: float) -> None:
        size = round(self.cell_size * scale)
        image = pygame.transform.smoothscale(sprite, (size, size))
        canvas.blit(image, image.get_rect(center=self._cell_center(*pos)))

    def _cell_center(self, row: int, col: int) -> tuple[int, int]:
        return col * self.cell_size + self.cell_size // 2, row * self.cell_size + self.cell_size // 2

    def _play_human(self, frames: list[np.ndarray]) -> None:
        import pygame
        width, height = self.n_cols * self.cell_size, self.n_rows * self.cell_size
        if self._window is None:
            pygame.init()
            self._window = pygame.display.set_mode((width, height))
            self._clock = pygame.time.Clock()
        for frame in frames:
            surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            self._window.blit(surface, (0, 0))
            pygame.event.pump()
            pygame.display.update()
            self._clock.tick(self.metadata["render_fps"])

    def close(self) -> None:
        if self._window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
        self._window = self._clock = None
        self._sprites = None
