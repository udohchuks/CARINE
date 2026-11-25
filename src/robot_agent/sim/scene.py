"""Assemble the MuJoCo scene model from a SceneConfig using MjSpec."""

from __future__ import annotations

import mujoco
import numpy as np

from robot_agent.sim.config import CameraConfig, SceneConfig
from robot_agent.sim.objects import Catalog, PlacedItem, add_items, load_catalog


def _look_at_quat(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
) -> list[float]:
    """Compute a MuJoCo camera quaternion (w, x, y, z) looking from pos to target.

    MuJoCo cameras look along local -Z with local +Y up and local +X right.
    World +Z is used as the up reference.
    """
    forward = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    if norm < 1e-9:
        raise ValueError("Camera 'pos' and 'look_at' must not be identical")
    forward /= norm

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.999:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x_axis = np.cross(forward, world_up)
    x_axis /= float(np.linalg.norm(x_axis))
    z_axis = -forward
    y_axis = np.cross(z_axis, x_axis)

    rot = np.column_stack((x_axis, y_axis, z_axis))
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    return quat.tolist()


def _add_background(spec: mujoco.MjSpec, kind: str) -> None:
    """Add skybox and floor textures/materials for the requested background kind."""
    if kind != "generic_grey":
        raise ValueError(f"Unsupported background kind: {kind!r}")

    skybox = spec.add_texture()
    skybox.name = "skybox"
    skybox.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    skybox.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    skybox.rgb1 = [0.65, 0.65, 0.65]
    skybox.rgb2 = [0.45, 0.45, 0.45]
    skybox.width = 512
    skybox.height = 3072

    floor_tex = spec.add_texture()
    floor_tex.name = "floor_tex"
    floor_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    floor_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    floor_tex.rgb1 = [0.55, 0.55, 0.55]
    floor_tex.rgb2 = [0.48, 0.48, 0.48]
    floor_tex.mark = mujoco.mjtMark.mjMARK_EDGE
    floor_tex.markrgb = [0.60, 0.60, 0.60]
    floor_tex.width = 300
    floor_tex.height = 300

    floor_mat = spec.add_material()
    floor_mat.name = "floor_mat"
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    floor_mat.texrepeat = [5.0, 5.0]
    floor_mat.texuniform = True
    floor_mat.reflectance = 0.05


def _add_camera(spec: mujoco.MjSpec, name: str, cam_cfg: CameraConfig) -> None:
    """Register a placed camera or verify that a model-attached camera exists."""
    if cam_cfg.name_in_model is not None:
        if spec.camera(cam_cfg.name_in_model) is None:
            raise ValueError(
                f"Camera '{name}' references '{cam_cfg.name_in_model}', which is not in the robot model"
            )
        return

    assert cam_cfg.pos is not None and cam_cfg.look_at is not None and cam_cfg.fovy is not None
    cam = spec.worldbody.add_camera()
    cam.name = name
    cam.pos = list(cam_cfg.pos)
    cam.quat = _look_at_quat(cam_cfg.pos, cam_cfg.look_at)
    cam.fovy = cam_cfg.fovy


def build_model(
    cfg: SceneConfig,
    items: list[PlacedItem] | None = None,
    catalog: Catalog | None = None,
) -> mujoco.MjModel:
    """Assemble and compile the MuJoCo model described by cfg.

    When ``items`` are provided, adds them as free bodies resting on the table
    before compiling. Does not step physics or create a renderer.
    """
    spec = mujoco.MjSpec.from_file(str(cfg.robot.model))
    spec.option.timestep = cfg.timestep
    spec.visual.map.stiffness = cfg.viewer.drag_stiffness
    spec.visual.map.stiffnessrot = cfg.viewer.drag_stiffness_rot

    base = spec.body("base")
    if base is None:
        raise ValueError(f"Robot model '{cfg.robot.model}' has no 'base' body")
    base.pos = [
        cfg.robot.base_pos[0],
        cfg.robot.base_pos[1],
        cfg.table.height + cfg.robot.base_pos[2],
    ]

    _add_background(spec, cfg.background.kind)

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.material = "floor_mat"

    table = spec.worldbody.add_geom()
    table.name = "table"
    table.type = mujoco.mjtGeom.mjGEOM_BOX
    table.size = [
        cfg.table.size[0] / 2.0,
        cfg.table.size[1] / 2.0,
        cfg.table.thickness / 2.0,
    ]
    table.pos = [0.0, 0.0, cfg.table.height - cfg.table.thickness / 2.0]
    table.rgba = list(cfg.table.rgba)
    table.friction = [cfg.table.friction, 0.005, 0.0001]

    key_light = spec.worldbody.add_light()
    key_light.name = "key_light"
    key_light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    key_light.pos = [0.5, -0.5, 2.5]
    key_light.dir = [-0.25, 0.25, -1.0]
    key_light.diffuse = [0.8, 0.8, 0.8]
    key_light.specular = [0.2, 0.2, 0.2]
    key_light.castshadow = True

    fill_light = spec.worldbody.add_light()
    fill_light.name = "fill_light"
    fill_light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill_light.pos = [-0.5, 0.8, 2.0]
    fill_light.dir = [0.25, -0.35, -1.0]
    fill_light.diffuse = [0.35, 0.35, 0.35]
    fill_light.specular = [0.05, 0.05, 0.05]
    fill_light.castshadow = False

    for cam_name, cam_cfg in cfg.cameras.items():
        _add_camera(spec, cam_name, cam_cfg)

    if items:
        cat = load_catalog() if catalog is None else catalog
        add_items(
            spec,
            cat,
            items,
            table_top_z=cfg.table.height,
            base_xy=(cfg.robot.base_pos[0], cfg.robot.base_pos[1]),
        )

    return spec.compile()
