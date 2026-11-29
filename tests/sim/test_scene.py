"""Tests for MuJoCo scene assembly."""

import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from robot_agent.sim.config import load_scene_config, repo_root
from robot_agent.sim.scene import build_model
from robot_agent.sim.units import JOINT_NAMES

DEFAULT_CONFIG = "configs/scene/default.yaml"


def _write_config(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _default_raw() -> dict:
    return yaml.safe_load((repo_root() / DEFAULT_CONFIG).read_text(encoding="utf-8"))


def test_default_config_works_from_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    model = build_model(load_scene_config())
    assert model.nu == len(JOINT_NAMES)


def test_config_rejects_unknown_key(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["table"]["colour"] = "red"
    with pytest.raises(ValueError, match="colour"):
        load_scene_config(_write_config(tmp_path, raw))


def test_config_rejects_missing_key(tmp_path: Path) -> None:
    raw = _default_raw()
    del raw["home_pose"]
    with pytest.raises(ValueError, match="home_pose"):
        load_scene_config(_write_config(tmp_path, raw))


def test_build_model_actuators_and_cameras() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    model = build_model(cfg)

    actuators = tuple(model.actuator(i).name for i in range(model.nu))
    assert actuators == JOINT_NAMES

    cameras = {model.camera(i).name for i in range(model.ncam)}
    assert "scene" in cameras
    assert "wrist_cam" in cameras

    expected_dt = 1.0 / (cfg.control.rate_hz * cfg.physics.substeps)
    assert math.isclose(model.opt.timestep, expected_dt, abs_tol=1e-12)

    base_pos = model.body("base").pos
    assert np.allclose(base_pos, [0.0, 0.0, cfg.table.height])


def test_table_rgba_comes_from_config() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    new_rgba = (0.8, 0.1, 0.2, 1.0)
    custom_cfg = replace(cfg, table=replace(cfg.table, rgba=new_rgba))

    model = build_model(custom_cfg)
    table_geom = model.geom("table")
    assert np.allclose(table_geom.rgba, new_rgba, atol=1e-6)


def test_scene_camera_points_at_look_at() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    model = build_model(cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam_cfg = cfg.cameras["scene"]
    assert cam_cfg.pos is not None and cam_cfg.look_at is not None

    cam_id = model.camera("scene").id
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    # MuJoCo cameras look along their local -Z axis.
    look_dir = -cam_mat[:, 2]

    expected_dir = np.asarray(cam_cfg.look_at) - np.asarray(cam_cfg.pos)
    expected_dir /= np.linalg.norm(expected_dir)

    assert np.allclose(cam_pos, cam_cfg.pos, atol=1e-6)
    assert np.allclose(look_dir, expected_dir, atol=1e-6)


@pytest.mark.parametrize("bg_kind", ["lab_room", "studio", "generic_grey"])
def test_supported_backgrounds_compile(bg_kind: str) -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    custom_cfg = replace(cfg, background=replace(cfg.background, kind=bg_kind))
    model = build_model(custom_cfg)
    assert model.nbody > 1
