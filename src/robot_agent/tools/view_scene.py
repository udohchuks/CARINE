"""Interactive MuJoCo viewer running the scripted leader on the SO-101 arm."""

from __future__ import annotations

import argparse
import time

import mujoco.viewer

from robot_agent.leaders.scripted import ScriptedLeader
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.tools.viewer_delay import add_start_delay_arg, hold_before_start


def main(argv: list[str] | None = None) -> None:
    """Open the MuJoCo passive viewer and drive the arm at the configured control rate."""
    parser = argparse.ArgumentParser(description="View the SO-101 MuJoCo scene.")
    parser.add_argument(
        "--config",
        default=None,
        help="Scene YAML config (default: configs/scene/default.yaml in the repository).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Stop after this many seconds (default: loop until the window closes).",
    )
    add_start_delay_arg(parser)
    args = parser.parse_args(argv)

    cfg = load_scene_config(args.config)
    follower = SimFollower(cfg)
    leader = ScriptedLeader(home=cfg.home_pose)
    follower.reset()
    leader.reset()

    dt = 1.0 / cfg.control.rate_hz
    tick = 0
    try:
        with mujoco.viewer.launch_passive(follower.model, follower.data) as viewer:
            if not hold_before_start(viewer, args.start_delay):
                return
            start = time.perf_counter()
            while viewer.is_running():
                elapsed = time.perf_counter() - start
                if args.duration is not None and elapsed >= args.duration:
                    break

                follower.send_action(leader.get_action(elapsed))
                follower.step()
                viewer.sync()

                tick += 1
                remaining = (tick * dt) - (time.perf_counter() - start)
                if remaining > 0.0:
                    time.sleep(remaining)
    finally:
        follower.close()


if __name__ == "__main__":
    main()
