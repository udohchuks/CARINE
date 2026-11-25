"""Capture PNG images from the scene and wrist cameras."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from robot_agent.sim.config import load_scene_config, repo_root
from robot_agent.sim.follower import SimFollower


def main(argv: list[str] | None = None) -> None:
    """Reset the follower, step 30 ticks, and save scene.png and wrist.png."""
    parser = argparse.ArgumentParser(description="Capture scene and wrist camera PNGs.")
    parser.add_argument(
        "--config",
        default=None,
        help="Scene YAML config (default: configs/scene/default.yaml in the repository).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Directory for scene.png and wrist.png (default: outputs/cameras in the repository).",
    )
    args = parser.parse_args(argv)

    cfg = load_scene_config(args.config)
    follower = SimFollower(cfg)
    try:
        follower.reset()
        for _ in range(30):
            follower.step()
        obs = follower.get_observation()
    finally:
        follower.close()

    out_dir = repo_root() / "outputs" / "cameras" if args.out is None else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for cam_name in cfg.cameras:
        out_path = out_dir / f"{cam_name}.png"
        Image.fromarray(obs[cam_name]).save(out_path)
        print(out_path)


if __name__ == "__main__":
    main()
