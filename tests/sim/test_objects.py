"""Tests for the object/container catalog and MjSpec item builders."""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_agent.sim.objects import PlacedItem, add_items, load_catalog


def test_load_default_catalog() -> None:
    catalog = load_catalog()
    assert len(catalog.objects) == 12
    assert set(catalog.containers.keys()) == {"box", "bin_left", "bin_right"}
    assert catalog.objects["blue_pen"].horizontal is True
    assert catalog.objects["red_pen"].horizontal is True
    assert catalog.objects["red_ball"].shape == "sphere"


def test_unknown_key_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad_catalog.yaml"
    bad.write_text(
        "objects:\n"
        "  cube:\n"
        "    category: toy\n"
        "    colour: red\n"
        "    shape: box\n"
        "    size: [0.03, 0.03, 0.03]\n"
        "    mass: 0.02\n"
        "    friction: 0.9\n"
        "    rgba: [1, 0, 0, 1]\n"
        "    bogus_key: 42\n"
        "containers:\n"
        "  box:\n"
        "    inner_size: [0.14, 0.12, 0.06]\n"
        "    wall: 0.004\n"
        "    mass: 0.25\n"
        "    colour: brown\n"
        "    rgba: [0.5, 0.3, 0.2, 1]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        load_catalog(bad)


def test_add_all_shapes_and_container() -> None:
    catalog = load_catalog()
    spec = mujoco.MjSpec()
    items = [
        PlacedItem("green_block", (0.20, 0.0), yaw=0.2),
        PlacedItem("blue_pen", (0.20, 0.10), yaw=0.0),
        PlacedItem("red_ball", (0.20, -0.10), yaw=0.0),
        PlacedItem("box", (0.18, -0.20), yaw=0.0),
    ]
    add_items(spec, catalog, items, table_top_z=0.75)
    model = spec.compile()

    # Box object
    block_geom = model.geom("green_block_geom")
    assert block_geom.type == mujoco.mjtGeom.mjGEOM_BOX
    assert np.allclose(block_geom.size, [0.015, 0.015, 0.015], atol=1e-6)
    assert math.isclose(model.body("green_block").mass[0], 0.02, abs_tol=1e-6)

    # Cylinder object
    pen_geom = model.geom("blue_pen_geom")
    assert pen_geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert np.allclose(pen_geom.size[:2], [0.006, 0.07], atol=1e-6)
    assert math.isclose(model.body("blue_pen").mass[0], 0.012, abs_tol=1e-6)

    # Sphere object
    ball_geom = model.geom("red_ball_geom")
    assert ball_geom.type == mujoco.mjtGeom.mjGEOM_SPHERE
    assert math.isclose(ball_geom.size[0], 0.02, abs_tol=1e-6)
    assert math.isclose(model.body("red_ball").mass[0], 0.02, abs_tol=1e-6)

    # Container has 5 geoms (floor + 4 walls)
    box_body_id = model.body("box").id
    box_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == box_body_id]
    assert len(box_geoms) == 5
    assert math.isclose(model.body("box").mass[0], 0.25, abs_tol=1e-6)


class _DummyRenderer:
    def __init__(self, sizes: dict[str, tuple[int, int]]) -> None:
        self._sizes = sizes

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        w, h = self._sizes[camera]
        return np.zeros((h, w, 3), dtype=np.uint8)


def test_follower_with_placed_items_stays_resting_on_table() -> None:
    from robot_agent.sim.config import load_scene_config
    from robot_agent.sim.follower import SimFollower
    from robot_agent.sim.state import PrivilegedState

    cfg = load_scene_config()
    catalog = load_catalog()
    items = [
        PlacedItem("green_block", (0.20, 0.05), yaw=0.3),
        PlacedItem("blue_pen", (0.22, -0.05), yaw=0.1),
        PlacedItem("box", (0.18, -0.20), yaw=0.0),
    ]
    dummy = _DummyRenderer({k: v.size for k, v in cfg.cameras.items()})
    follower = SimFollower(cfg, items=items, catalog=catalog, renderer_override=dummy)
    state = PrivilegedState(follower.model, follower.data)

    start_z = {item.name: float(state.body_pose(item.name)[0][2]) for item in items}

    for _ in range(30):
        follower.step()

    for item in items:
        z_now = float(state.body_pose(item.name)[0][2])
        assert abs(z_now - start_z[item.name]) <= 0.005

    obs = follower.get_observation()
    for item in items:
        assert item.name not in obs
