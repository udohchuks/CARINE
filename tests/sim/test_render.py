"""Tests for the renderer interface and ClassicRenderer."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from robot_agent.sim.config import load_scene_config
from robot_agent.sim.render import ClassicRenderer, make_renderer
from robot_agent.sim.scene import build_model

DEFAULT_CONFIG = "configs/scene/default.yaml"


def test_classic_renderer_renders_both_cameras() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    model = build_model(cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = make_renderer(cfg, model)
    assert isinstance(renderer, ClassicRenderer)
    try:
        for cam_name, cam_cfg in cfg.cameras.items():
            width, height = cam_cfg.size
            img = renderer.render(data, cam_name)
            assert img.shape == (height, width, 3)
            assert img.dtype == np.uint8
            # Image should not be flat (all pixels the exact same colour).
            assert np.std(img) > 1.0
    finally:
        renderer.close()


def test_unknown_renderer_raises_not_implemented() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    model = build_model(cfg)
    filament_cfg = replace(cfg, renderer="filament")

    with pytest.raises(NotImplementedError, match="renderer 'filament' is planned for step 0a.2"):
        make_renderer(filament_cfg, model)
