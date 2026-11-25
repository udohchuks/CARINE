# Self-evolving robotic agent

Research code for a robotic agent system that improves over time and becomes reliable. A large model improves every part of the system between deployments: its data, models, simulation environment and harness. A small model runs the system during a task.

This work is currently part of a research course.

![System overview](docs/system_overview.svg)

## The four layers

| Layer | Role |
|---|---|
| System 3 | A frontier LLM. Works offline: reads logs and proposes improvements, which pass a gate on change before they are deployed |
| System 2 | The orchestrator. Either a small trained model, or a large model that uses skills |
| System 1 | The executors: code skills, plus a vision-language-action (VLA) policy for contact-rich steps |
| System 0 | The body layer: the SO-101 servo loop, safety limits and contact events |

## Hardware and simulation

- Arm: SO-101, with Feetech STS3215 position servos.
- Simulator: MuJoCo.
- Robot learning stack: LeRobot.

## Status

Early. The first build stages are in progress: the simulation setup, one action queue for code skills and the VLA, and the first code skill.

## Install

```bash
uv sync --extra sim --extra dev
```

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

## Run

Run these from the repository folder, in a normal terminal (they open a window).

| Command | What it does |
|---|---|
| `uv run view-scene` | The arm alone, moving through a scripted motion |
| `uv run view-task --task order_kitting --seed 3` | An order-kitting episode: objects, look-alikes and a box. Prints the instruction and a live score every second |
| `uv run view-task --task sort_and_tidy --seed 3` | A sort-and-tidy episode: mixed objects and two bins, with a live score |
| `uv run view-task --task order_kitting --seed 3 --disturbance move` | The same episode with a disturbance (`move`, `drop` or `add`) |
| `uv run view-task --task order_kitting --seed 3 --place white_eraser=box,white_die=box` | Moves objects into containers 1 s after the start, without the mouse, so you can watch the score reach success. The tool prints the episode's object names |
| `uv run capture-cameras` | Saves the scene and wrist camera images to `outputs/cameras/` (no window) |
| `uv run make-episodes --task order_kitting --n 20` | Writes 20 episodes to `outputs/episodes/` (no window). Seeds 0–999 are for development; 10000–10999 are held out for testing |
| `uv run pytest` | Runs all tests (no window) |

**In the viewer:** there is no robot policy yet, so the arm holds its ready pose. Move objects yourself: **double-click** an object to select it, then **Ctrl + right-drag** to slide it on the table, and **Ctrl + Shift + right-drag** to lift it over a container wall (Ctrl + left-drag rotates it). The drag strength is `viewer.drag_stiffness` in `configs/scene/default.yaml`. Drop the right objects into the box or bins and watch the printed score reach success. Press `[` or `]` to switch to the `scene` or `wrist_cam` camera, and Esc to return to the free camera. Close the window to stop.

"Left" and "right" bins are from the arm's point of view (facing forward). The scene camera looks back at the arm, so they appear mirrored in its image.

**Start delay:** `view-scene` and `view-task` show the scene for 3 s before the simulation starts, so the window is open when the motion begins. Change it with `--start-delay 5`, or turn it off with `--start-delay 0`.

**Without a display** (cloud machines, automated checks): add `--duration 5 --start-delay 0` to `view-scene` or `view-task` so they stop by themselves, and on Linux set `MUJOCO_GL=egl` for the camera tools.
