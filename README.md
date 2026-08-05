# Kraken Crossing

[![Tests](https://github.com/4l3xv33/kraken-crossing/actions/workflows/tests.yml/badge.svg)](https://github.com/4l3xv33/kraken-crossing/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/kraken-crossing.svg)](https://pypi.org/project/kraken-crossing/)
[![Python](https://img.shields.io/pypi/pyversions/kraken-crossing.svg)](https://pypi.org/project/kraken-crossing/)
[![License: MIT](https://img.shields.io/github/license/4l3xv33/kraken-crossing.svg)](https://github.com/4l3xv33/kraken-crossing/blob/main/LICENSE)

`Kraken Crossing` is an original Gymnasium environment for learning and experimenting with tabular reinforcement learning. At night, a pirate ship must cross unpredictable water, avoid six hidden whirlpools, defeat a Kraken when necessary, and find a hidden treasure chest.

![A trained Kraken Crossing episode shown from the agent and omniscient perspectives](https://raw.githubusercontent.com/4l3xv33/kraken-crossing/main/docs/kraken-crossing-demo.gif)

The environment combines a compact discrete state space with stochastic eight-directional movement, persistent ship heading, and orientation-dependent port and starboard cannons. The graphics visualize the underlying state and transitions; image pixels are never passed to the included Q-learning algorithm.

## Install and quick start

Kraken Crossing requires Python 3.11 or newer.

```powershell
python -m pip install kraken-crossing
```

Importing `kraken_crossing` registers `KrakenCrossing-v0` with Gymnasium:

```python
import gymnasium as gym
import kraken_crossing

env = gym.make("KrakenCrossing-v0")
observation, info = env.reset(seed=7)
env.action_space.seed(7)

terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

env.close()
```

Use the exported `Action` enum when selecting a specific action:

```python
import gymnasium as gym
import kraken_crossing
from kraken_crossing import Action

env = gym.make("KrakenCrossing-v0")
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(Action.EAST)
env.close()
```

## Environment specification

The default environment uses this fixed 8×8 map:

```text
S...W...
.....W..
.W......
...K..W.
........
..W.....
.....W..
.......T
```

| Symbol | Meaning |
| --- | --- |
| `S` | Starting water |
| `.` | Open water |
| `W` | Hidden terminal whirlpool |
| `K` | Kraken |
| `T` | Hidden terminal treasure |

The agent starts at `S`, facing east, with the Kraken alive. The agent-view renderer reveals only the ship's current tile and any cells briefly illuminated by cannon fire.

### Observation space

The observation space is `Discrete(1024)`. The environment returns one integer observation, not a tuple or vector. That integer is a compact encoding of:

- 64 row-major ship positions
- 2 Kraken conditions: alive or defeated
- 8 ship headings

For tabular Q-learning, the observation is simply the row index to consult or update. The selected action is the column:

```python
action_values = q_table[observation]
chosen_value = q_table[observation, action]
```

The encoding does not perform learning or add information. It only assigns a unique Q-table row to every `(position, Kraken condition, heading)` combination. Standard tabular Q-learning treats those 1,024 rows as separate states, even when two observations share the same position or heading.

All three components are zero-indexed. The Kraken component records whether the Kraken has been defeated, not whether it is alive:

| Component | Values |
| --- | --- |
| Position | `0` through `63`, in row-major order |
| Kraken defeated | `0` = alive, `1` = defeated |
| Heading | `0` through `7`, as listed below |

Rows and columns are also zero-indexed. Position `0` is the top-left cell `(0, 0)`, position `7` is the top-right cell `(0, 7)`, and position `63` is the bottom-right cell `(7, 7)`:

| Row | Column 0 | Column 1 | Column 2 | Column 3 | Column 4 | Column 5 | Column 6 | Column 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` |
| `1` | `8` | `9` | `10` | `11` | `12` | `13` | `14` | `15` |
| `2` | `16` | `17` | `18` | `19` | `20` | `21` | `22` | `23` |
| `3` | `24` | `25` | `26` | `27` | `28` | `29` | `30` | `31` |
| `4` | `32` | `33` | `34` | `35` | `36` | `37` | `38` | `39` |
| `5` | `40` | `41` | `42` | `43` | `44` | `45` | `46` | `47` |
| `6` | `48` | `49` | `50` | `51` | `52` | `53` | `54` | `55` |
| `7` | `56` | `57` | `58` | `59` | `60` | `61` | `62` | `63` |

For a position `(row, column)` on the default map:

```python
position = row * 8 + column
observation = (position * 2 + int(kraken_defeated)) * 8 + heading
```

Headings use the same integer values as the eight movement actions:

| Value | Heading |
| ---: | --- |
| `0` | North |
| `1` | Northeast |
| `2` | East |
| `3` | Southeast |
| `4` | South |
| `5` | Southwest |
| `6` | West |
| `7` | Northwest |

For example, the initial state is position `0`, Kraken-defeated value `0` (alive), and heading `2` (east), so its encoded observation is:

```python
(0 * 2 + 0) * 8 + 2 == 2
```

At that same top-left position with the Kraken defeated and the ship still facing east, the observation is:

```python
(0 * 2 + 1) * 8 + 2 == 10
```

Decode any observation without reproducing the formula:

```python
position, kraken_defeated, heading = env.unwrapped.decode_observation(observation)
```

`position` is returned as `(row, column)`, `kraken_defeated` as a Boolean, and `heading` as an integer from `0` through `7`.

### Action space

The action space is `Discrete(10)`.

| Value | Enum | Behavior |
| ---: | --- | --- |
| `0` | `Action.NORTH` | Attempt to move north |
| `1` | `Action.NORTHEAST` | Attempt to move northeast |
| `2` | `Action.EAST` | Attempt to move east |
| `3` | `Action.SOUTHEAST` | Attempt to move southeast |
| `4` | `Action.SOUTH` | Attempt to move south |
| `5` | `Action.SOUTHWEST` | Attempt to move southwest |
| `6` | `Action.WEST` | Attempt to move west |
| `7` | `Action.NORTHWEST` | Attempt to move northwest |
| `8` | `Action.FIRE_PORT` | Fire 90° left of the current heading |
| `9` | `Action.FIRE_STARBOARD` | Fire 90° right of the current heading |

Each movement attempt resolves uniformly among five possible directions: the intended direction, the two neighboring directions on its left, and the two neighboring directions on its right. Each has probability `0.20`. The ship faces the direction it actually moves. An outcome that would leave the map keeps the ship in place and does not change its heading.

A cannonball defeats the living Kraken when it lies anywhere along the selected row, column, or diagonal ray. Otherwise the shot misses. Firing does not move the ship or end the episode.

### Rewards and episode endings

| Event | Reward | Episode result |
| --- | ---: | --- |
| Find treasure | `+10.00` | `terminated=True` |
| Enter whirlpool | `-10.00` | `terminated=True` |
| Collide with living Kraken | `-5.00` | Continues; ship remains in place |
| Ordinary move | `-0.01` | Continues |
| Defeat Kraken | `-0.01` | Continues |
| Miss with cannon | `-0.25` | Continues |

`gym.make("KrakenCrossing-v0")` applies Gymnasium's `TimeLimit` wrapper. An episode that has not terminated after 200 steps returns `truncated=True`.

Constructing `KrakenCrossingEnv()` directly does not apply that wrapper, so its `truncated` value remains `False` unless you add a wrapper yourself:

```python
import gymnasium as gym
from kraken_crossing import KrakenCrossingEnv

env = gym.wrappers.TimeLimit(KrakenCrossingEnv(), max_episode_steps=200)
```

### Info dictionary

Both `reset()` and `step()` return an `info` dictionary.

| Key | Value |
| --- | --- |
| `ship_position` | Current `(row, column)` tuple |
| `heading` | Current integer heading |
| `heading_name` | Human-readable heading name |
| `kraken_defeated` | Whether the Kraken has been defeated |
| `event` | Latest transition outcome |

Possible event names are `reset`, `move`, `treasure`, `whirlpool`, `kraken_collision`, `kraken_defeated`, and `fire_miss`.

## Rendering

The environment supports `human` and `rgb_array` render modes at 12 frames per second.

```python
env = gym.make(
    "KrakenCrossing-v0",
    render_mode="rgb_array",
    render_view="agent",
)
```

- `render_view="agent"` is the intended dark experience.
- `render_view="omniscient"` reveals the full map for debugging and teaching.
- `render_mode="rgb_array"` returns NumPy image arrays.
- `render_mode="human"` plays transitions in a Pygame window.

With `rgb_array`, inspect either viewpoint without changing the configured view:

```python
agent_frame = env.unwrapped.render_for_view("agent")
full_frame = env.unwrapped.render_for_view("omniscient")
```

Each call to `step()` can produce multiple animation frames:

```python
frames = env.unwrapped.render_transition_frames()
```

Always call `env.close()` when finished, especially after using `human` rendering.

## Training and notebook

The package includes reusable tabular Q-learning helpers:

```python
from kraken_crossing.q_learning import evaluate, train

q_table, episode_rewards = train(episodes=100_000, seed=7)
metrics = evaluate(q_table, episodes=5_000, seed=10_000)
```

The default training configuration is:

- Learning rate (`alpha`): `0.10`
- Discount factor (`gamma`): `0.99`
- Exploration (`epsilon`): `0.05 + 0.95 * exp(-0.00005 * episode)`
- Randomized tie-breaking between equal Q-values
- Maximum episode length: 200 steps through the registered environment

The notebook, command-line examples, and development tools are repository files; they are not installed by pip. Clone the repository to use them:

```powershell
git clone https://github.com/4l3xv33/kraken-crossing.git
cd kraken-crossing
conda env create -f environment.yml
conda activate kraken-crossing-env
python -m ipykernel install --user --name kraken-crossing-env --display-name "Kraken Crossing"
```

Then open the [Q-learning notebook](https://github.com/4l3xv33/kraken-crossing/blob/main/notebooks/kraken_crossing_q_learning.ipynb), train from the command line, or watch a random agent:

```powershell
python examples\train_q_learning.py --episodes 100000
python examples\watch_random_agent.py
```

The notebook trains for 50,000 episodes and evaluates over 2,000 separately seeded episodes. It displays synchronized agent and omniscient views inline.

## Customization

Construct the class directly to supply a custom rectangular map, reward schedule, cell size, or render view:

```python
from kraken_crossing import KrakenCrossingEnv, RewardSchedule

custom_map = (
    "S...",
    ".W..",
    "..K.",
    "...T",
)

env = KrakenCrossingEnv(
    desc=custom_map,
    reward_schedule=RewardSchedule(
        treasure=20.0,
        whirlpool=-10.0,
        kraken_collision=-5.0,
        step=-0.01,
        fire_hit=-0.01,
        fire_miss=-0.25,
    ),
    render_mode="rgb_array",
    render_view="omniscient",
    cell_size=64,
)
```

Maps must be nonempty and rectangular, contain exactly one `S`, `K`, and `T`, and use only `S`, `.`, `W`, `K`, and `T`. The observation-space size adapts to the number of map cells. Directly constructed environments do not receive the registered 200-step `TimeLimit` automatically.

## Reproducibility

Pass a seed to `reset()` to reproduce environment transitions. Seed the action space separately when using `action_space.sample()`:

```python
observation, info = env.reset(seed=42)
env.action_space.seed(42)
```

Use separate seed ranges for training and evaluation. Exact routes can still differ across seeds because movement is intentionally stochastic.

## Development

After cloning the repository, install it in editable mode with its development dependencies:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
python -m twine check dist\*
```

The test suite checks Gymnasium conformance, registration, seeded transitions, observation encoding, movement probabilities, cannon behavior, and rendering.

## Limitations

- The included benchmark uses one fixed, hand-designed default map and reward schedule.
- The environment is fully tabular and does not provide pixels to the learning algorithm.
- Visual darkness does not make the fixed-map tabular problem formally partially observable: exact position is observed, and an agent can learn location-specific outcomes over repeated episodes.
- Results on this small environment should not be generalized to large-scale or continuous-control tasks.

## Artwork, citation, and license

Editable transparent artwork lives in `kraken_crossing/assets/base/`; packaged animation sheets live in `kraken_crossing/assets/runtime/`. See [ASSETS.md](https://github.com/4l3xv33/kraken-crossing/blob/main/ASSETS.md) for provenance and rebuild instructions.

A formal citation will be added when the accompanying preprint is available.

Kraken Crossing is released under the [MIT License](https://github.com/4l3xv33/kraken-crossing/blob/main/LICENSE).
