"""Tests for Episode JSONL round-trips and overlap-free tabletop layout."""

import math
import random
from pathlib import Path

from robot_agent.sim.objects import PlacedItem, load_catalog
from robot_agent.tasks.episode import Episode, read_jsonl, write_jsonl
from robot_agent.tasks.layout import (
    ContainerSlot,
    WorkspaceRegion,
    place_containers,
    place_objects,
)


def test_episode_jsonl_round_trip(tmp_path: Path) -> None:
    episodes = [
        Episode(
            task="order_kitting",
            seed=1,
            instruction="Pack the blue pen and the white die into the box.",
            items=[
                PlacedItem("box", (0.18, -0.20), 0.0),
                PlacedItem("blue_pen", (0.20, 0.05), 0.4),
                PlacedItem("white_die", (0.16, 0.10), -1.2),
            ],
            targets=["blue_pen", "white_die"],
            time_limit_s=50.0,
        ),
        Episode(
            task="sort_and_tidy",
            seed=2,
            instruction="Tidy the table: stationery in the left bin, toys in the right bin.",
            items=[
                PlacedItem("bin_left", (0.16, 0.22), 0.0),
                PlacedItem("bin_right", (0.16, -0.22), 0.0),
                PlacedItem("pink_eraser", (0.22, 0.0), 0.1),
                PlacedItem("green_block", (0.18, 0.04), -0.5),
            ],
            targets={"pink_eraser": "bin_left", "green_block": "bin_right"},
            time_limit_s=44.0,
        ),
    ]
    path = tmp_path / "episodes.jsonl"
    write_jsonl(path, episodes)
    loaded = read_jsonl(path)
    assert loaded == episodes


def test_layout_200_seeds_no_overlaps_and_inside_region() -> None:
    catalog = load_catalog()
    region = WorkspaceRegion()
    min_gap = 0.015
    slots = {
        "bin_left": ContainerSlot((0.16, 0.22), jitter=0.02),
        "bin_right": ContainerSlot((0.16, -0.22), jitter=0.02),
    }
    object_names = [
        "blue_pen",
        "pink_eraser",
        "yellow_notepad",
        "red_toy_car",
        "green_block",
        "white_die",
    ]

    for seed in range(200):
        rng = random.Random(seed)
        containers = place_containers(slots, rng)
        objects = place_objects(
            object_names,
            catalog,
            rng,
            region=region,
            min_gap=min_gap,
            existing=containers,
        )
        assert [obj.name for obj in objects] == object_names

        # Check every placed object is inside the annular sector.
        for obj in objects:
            r = math.hypot(obj.pos[0], obj.pos[1])
            angle = math.atan2(obj.pos[1], obj.pos[0])
            assert region.r_min - 1e-9 <= r <= region.r_max + 1e-9
            assert abs(angle) <= region.half_angle_rad + 1e-9

        # Check pairwise clearance across all objects and containers.
        all_items = containers + objects
        for i in range(len(all_items)):
            for j in range(i + 1, len(all_items)):
                a, b = all_items[i], all_items[j]
                if catalog.is_container(a.name) and catalog.is_container(b.name):
                    continue
                dist = math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1])
                req = catalog.footprint_radius(a.name) + catalog.footprint_radius(b.name) + min_gap
                assert dist >= req - 1e-9


def test_same_seed_gives_same_layout() -> None:
    catalog = load_catalog()
    names = ["blue_pen", "red_toy_car", "green_block", "red_ball"]
    a = place_objects(names, catalog, random.Random(42))
    b = place_objects(names, catalog, random.Random(42))
    assert a == b
