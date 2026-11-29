"""Tests for the object/container catalog and MjSpec item builders."""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_agent.sim.objects import PlacedItem, add_items, filter_catalog, load_catalog

PRIMITIVE_CATALOG = Path("configs/objects/catalog_primitive.yaml")
GSO_CATALOG = Path("configs/objects/catalog_gso.yaml")
ALL_CATALOG = Path("configs/objects/catalog_all.yaml")


def test_load_default_catalog() -> None:
    catalog = load_catalog()
    assert len(catalog.objects) == 10
    assert set(catalog.containers.keys()) == {"box", "bin_left", "bin_right"}
    for spec in catalog.objects.values():
        assert spec.shape == "mesh"
        assert len(spec.size) == 3
        assert all(s > 0.0 for s in spec.size)
        assert len(spec.collision_meshes) >= 1
        assert spec.asset is not None and spec.asset.is_dir()


def test_load_alternate_catalogs_and_filter() -> None:
    gso = load_catalog(GSO_CATALOG)
    assert len(gso.objects) == 9
    combined = load_catalog(ALL_CATALOG)
    assert len(combined.objects) == 19
    subset = filter_catalog(combined, ["lemon", "marker", "police_car"])
    assert set(subset.objects.keys()) == {"lemon", "marker", "police_car"}
    assert set(subset.containers.keys()) == {"box", "bin_left", "bin_right"}


def test_load_primitive_catalog() -> None:
    catalog = load_catalog(PRIMITIVE_CATALOG)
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


def test_add_all_primitive_shapes_and_container() -> None:
    catalog = load_catalog(PRIMITIVE_CATALOG)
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


def test_add_mesh_object_has_catalog_mass_and_textured_visual() -> None:
    catalog = load_catalog()
    spec = mujoco.MjSpec()
    items = [
        PlacedItem("lemon", (0.20, 0.0), yaw=0.2),
        PlacedItem("marker", (0.22, 0.12), yaw=-0.3),
    ]
    add_items(spec, catalog, items, table_top_z=0.75)
    model = spec.compile()

    for name in ("lemon", "marker"):
        obj_spec = catalog.objects[name]
        assert math.isclose(model.body(name).mass[0], obj_spec.mass, abs_tol=1e-6)

        vis_geom = model.geom(f"{name}_visual")
        assert vis_geom.type == mujoco.mjtGeom.mjGEOM_MESH
        assert vis_geom.group == 2
        assert vis_geom.contype == 0
        assert vis_geom.conaffinity == 0
        assert vis_geom.matid >= 0

        body_id = model.body(name).id
        col_geoms = [
            i
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == body_id and model.geom_group[i] == 3
        ]
        assert len(col_geoms) == len(obj_spec.collision_meshes)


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
        PlacedItem("lemon", (0.20, 0.06), yaw=0.3),
        PlacedItem("marker", (0.22, -0.05), yaw=0.1),
        PlacedItem("foam_brick", (0.26, 0.02), yaw=-0.4),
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
