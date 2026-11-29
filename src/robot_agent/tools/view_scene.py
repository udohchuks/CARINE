"""Interactive MuJoCo viewer for the SO-101 arm and any custom set of tabletop objects."""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import replace

import mujoco.viewer

from robot_agent.leaders.scripted import ScriptedLeader
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import PlacedItem, load_catalog
from robot_agent.sim.scene import SUPPORTED_BACKGROUNDS
from robot_agent.tasks.layout import ContainerSlot, place_containers, place_objects
from robot_agent.tools.viewer_delay import add_start_delay_arg, hold_before_start

_DEFAULT_CONTAINER_SLOTS: dict[str, ContainerSlot] = {
    "box": ContainerSlot((0.18, -0.20), jitter=0.0),
    "bin_left": ContainerSlot((0.16, 0.22), jitter=0.0),
    "bin_right": ContainerSlot((0.16, -0.22), jitter=0.0),
}


def build_custom_items(
    names: list[str],
    catalog_path: str | None = None,
    seed: int = 0,
) -> tuple[list[PlacedItem], object]:
    """Place an arbitrary list of catalog objects/containers overlap-free on the table."""
    catalog = load_catalog(catalog_path)
    rng = random.Random(seed)
    cont_names = [n for n in names if catalog.is_container(n)]
    obj_names = [n for n in names if not catalog.is_container(n)]

    unknown = [n for n in obj_names if n not in catalog.objects]
    if unknown:
        known = ", ".join(sorted(catalog.objects))
        raise SystemExit(f"Unknown object(s): {', '.join(unknown)}. Available: {known}")

    slots = {
        c: _DEFAULT_CONTAINER_SLOTS.get(c, ContainerSlot((0.18, -0.20), jitter=0.0))
        for c in cont_names
    }
    containers = place_containers(slots, rng) if slots else []
    objects = place_objects(obj_names, catalog, rng, existing=containers) if obj_names else []
    return containers + objects, catalog


def main(argv: list[str] | None = None) -> None:
    """Open the MuJoCo passive viewer with optional custom objects and background."""
    parser = argparse.ArgumentParser(description="View the SO-101 MuJoCo scene.")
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
        help=(
            "Comma-separated catalog objects/containers to place on the table "
            "(e.g. 'lemon,marker,padlock,box')."
        ),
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
        "--duration",
        type=float,
        default=None,
        help="Stop after this many seconds (default: loop until the window closes).",
    )
    add_start_delay_arg(parser)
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
