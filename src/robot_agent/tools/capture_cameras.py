"""Capture PNG images from the scene and wrist cameras."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from PIL import Image

from robot_agent.sim.config import load_scene_config, repo_root
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.scene import SUPPORTED_BACKGROUNDS
from robot_agent.tools.view_scene import build_custom_items


def main(argv: list[str] | None = None) -> None:
    """Reset the follower, step 30 ticks, and save scene.png and wrist.png."""
    parser = argparse.ArgumentParser(description="Capture scene and wrist camera PNGs.")
    parser.add_argument(
        "--config",
        default=None,
        help="Scene YAML config (default: configs/scene/default.yaml in the repository).",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Object catalog YAML (default: configs/objects/catalog.yaml).",
    )
    parser.add_argument(
        "--objects",
        default=None,
        help="Optional comma-separated catalog objects/containers to place on the table.",
    )
    parser.add_argument(
        "--background",
        choices=SUPPORTED_BACKGROUNDS,
        default=None,
        help="Override scene background kind (lab_room, studio, generic_grey).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Layout RNG seed when --objects is used (default: 0).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Directory for scene.png and wrist.png (default: outputs/cameras in the repository).",
    )
    args = parser.parse_args(argv)

    cfg = load_scene_config(args.config)
    if args.background is not None:
        cfg = replace(cfg, background=replace(cfg.background, kind=args.background))

    items = None
    catalog = None
    if args.objects:
        requested = [p.strip() for p in args.objects.split(",") if p.strip()]
        items, catalog = build_custom_items(requested, catalog_path=args.catalog, seed=args.seed)

    follower = SimFollower(cfg, items=items, catalog=catalog)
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
