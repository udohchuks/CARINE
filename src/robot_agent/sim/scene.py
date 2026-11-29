"""Assemble the MuJoCo scene model from a SceneConfig using MjSpec."""

from __future__ import annotations

import mujoco
import numpy as np

from robot_agent.sim.config import CameraConfig, SceneConfig, resolve_path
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


SUPPORTED_BACKGROUNDS = ("generic_grey", "lab_room", "studio")


def _add_visual_box(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    half_size: list[float],
    material: str,
) -> None:
    geom = spec.worldbody.add_geom()
    geom.name = name
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.pos = pos
    geom.size = half_size
    geom.material = material
    geom.group = 2
    geom.contype = 0
    geom.conaffinity = 0


def _add_background(spec: mujoco.MjSpec, kind: str) -> None:
    """Add skybox, floor, tabletop, and optional room architecture for ``kind``."""
    if kind not in SUPPORTED_BACKGROUNDS:
        raise ValueError(
            f"Unsupported background kind: {kind!r} (expected one of {SUPPORTED_BACKGROUNDS})"
        )

    skybox = spec.add_texture()
    skybox.name = "skybox"
    skybox.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    skybox.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    skybox.rgb1 = [0.82, 0.85, 0.89] if kind != "studio" else [0.90, 0.91, 0.93]
    skybox.rgb2 = [0.56, 0.59, 0.63] if kind != "studio" else [0.76, 0.78, 0.80]
    skybox.width = 512
    skybox.height = 3072

    floor_tex = spec.add_texture()
    floor_tex.name = "floor_tex"
    floor_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    floor_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    if kind == "lab_room":
        floor_tex.rgb1 = [0.34, 0.35, 0.37]
        floor_tex.rgb2 = [0.32, 0.33, 0.35]
    elif kind == "studio":
        floor_tex.rgb1 = [0.76, 0.77, 0.78]
        floor_tex.rgb2 = [0.74, 0.75, 0.76]
    else:
        floor_tex.rgb1 = [0.36, 0.37, 0.39]
        floor_tex.rgb2 = [0.33, 0.34, 0.36]
    floor_tex.mark = mujoco.mjtMark.mjMARK_NONE
    floor_tex.width = 512
    floor_tex.height = 512

    floor_mat = spec.add_material()
    floor_mat.name = "floor_mat"
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    floor_mat.texrepeat = [2.0, 2.0]
    floor_mat.texuniform = True
    floor_mat.specular = 0.04
    floor_mat.shininess = 0.08
    floor_mat.reflectance = 0.01

    wood_path = resolve_path("models/textures/workbench_wood.png")
    if wood_path.is_file():
        table_tex = spec.add_texture()
        table_tex.name = "table_wood_tex"
        table_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        table_tex.file = str(wood_path.resolve())

        table_mat = spec.add_material()
        table_mat.name = "table_mat"
        table_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table_wood_tex"
        table_mat.texrepeat = [1.5, 1.5]
        table_mat.texuniform = True
        table_mat.specular = 0.12
        table_mat.shininess = 0.25
        table_mat.reflectance = 0.03

    leg_mat = spec.add_material()
    leg_mat.name = "table_leg_mat"
    leg_mat.rgba = [0.16, 0.17, 0.19, 1.0]
    leg_mat.specular = 0.32
    leg_mat.shininess = 0.45

    if kind == "lab_room":
        _add_lab_room_architecture(spec)


def _add_lab_room_architecture(spec: mujoco.MjSpec) -> None:
    """Add visual-only walls, baseboards, back-wall shelf/pegboard, and daylight window."""
    wall_mat = spec.add_material()
    wall_mat.name = "room_wall_mat"
    wall_mat.rgba = [0.90, 0.89, 0.86, 1.0]
    wall_mat.specular = 0.04
    wall_mat.shininess = 0.08
    wall_mat.emission = 0.10

    accent_mat = spec.add_material()
    accent_mat.name = "room_accent_mat"
    accent_mat.rgba = [0.24, 0.26, 0.29, 1.0]
    accent_mat.specular = 0.10
    accent_mat.shininess = 0.20

    baseboard_mat = spec.add_material()
    baseboard_mat.name = "room_baseboard_mat"
    baseboard_mat.rgba = [0.20, 0.21, 0.23, 1.0]
    baseboard_mat.specular = 0.10
    baseboard_mat.shininess = 0.20

    shelf_mat = spec.add_material()
    shelf_mat.name = "room_shelf_mat"
    shelf_mat.rgba = [0.64, 0.50, 0.37, 1.0]
    shelf_mat.specular = 0.10
    shelf_mat.shininess = 0.20
    shelf_mat.emission = 0.05

    window_mat = spec.add_material()
    window_mat.name = "room_window_mat"
    window_mat.rgba = [0.96, 0.98, 1.0, 1.0]
    window_mat.emission = 0.65

    crate_blue = spec.add_material()
    crate_blue.name = "room_crate_blue"
    crate_blue.rgba = [0.32, 0.48, 0.64, 1.0]
    crate_blue.specular = 0.08

    crate_warm = spec.add_material()
    crate_warm.name = "room_crate_warm"
    crate_warm.rgba = [0.68, 0.56, 0.42, 1.0]
    crate_warm.specular = 0.08

    # Enclosing walls (well clear of the table and robot cameras)
    wall_h = 2.6
    _add_visual_box(spec, "room_wall_back", [-1.35, 0.0, wall_h / 2.0], [0.04, 1.9, wall_h / 2.0], "room_wall_mat")
    _add_visual_box(spec, "room_wall_left", [0.45, -1.85, wall_h / 2.0], [1.85, 0.04, wall_h / 2.0], "room_wall_mat")
    _add_visual_box(spec, "room_wall_right", [0.45, 1.85, wall_h / 2.0], [1.85, 0.04, wall_h / 2.0], "room_wall_mat")
    _add_visual_box(spec, "room_wall_front", [2.25, 0.0, wall_h / 2.0], [0.04, 1.9, wall_h / 2.0], "room_wall_mat")

    # Baseboards
    _add_visual_box(spec, "room_base_back", [-1.30, 0.0, 0.055], [0.012, 1.85, 0.055], "room_baseboard_mat")
    _add_visual_box(spec, "room_base_left", [0.45, -1.80, 0.055], [1.80, 0.012, 0.055], "room_baseboard_mat")
    _add_visual_box(spec, "room_base_right", [0.45, 1.80, 0.055], [1.80, 0.012, 0.055], "room_baseboard_mat")

    # Back-wall dark pegboard panel + floating oak shelf with lab storage bins
    _add_visual_box(spec, "room_pegboard", [-1.30, 0.0, 1.25], [0.015, 0.72, 0.36], "room_accent_mat")
    _add_visual_box(spec, "room_shelf", [-1.20, 0.0, 1.72], [0.12, 0.72, 0.016], "room_shelf_mat")
    _add_visual_box(spec, "room_shelf_box_1", [-1.20, -0.38, 1.83], [0.08, 0.12, 0.09], "room_crate_blue")
    _add_visual_box(spec, "room_shelf_box_2", [-1.20, 0.36, 1.81], [0.08, 0.14, 0.07], "room_crate_warm")

    # Left-wall daylight window with frame
    _add_visual_box(spec, "room_window_frame", [0.15, -1.80, 1.55], [0.68, 0.02, 0.52], "room_accent_mat")
    _add_visual_box(spec, "room_window_pane", [0.15, -1.78, 1.55], [0.62, 0.008, 0.46], "room_window_mat")


def _add_table_frame(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    """Add visual-only legs, apron rails, and lower crossbar so the workbench is grounded."""
    tx, ty = cfg.table.size
    leg_h = cfg.table.height - cfg.table.thickness
    if leg_h <= 0.02:
        return
    leg_r = 0.022
    inset = 0.055
    xs = (-tx / 2.0 + inset, tx / 2.0 - inset)
    ys = (-ty / 2.0 + inset, ty / 2.0 - inset)
    for idx, (lx, ly) in enumerate((x, y) for x in xs for y in ys):
        _add_visual_box(spec, f"table_leg_{idx}", [lx, ly, leg_h / 2.0], [leg_r, leg_r, leg_h / 2.0], "table_leg_mat")

    # Under-table steel apron rails + rear lower crossbar
    rail_z = leg_h - 0.022
    span_x = (tx / 2.0 - inset) - leg_r
    span_y = (ty / 2.0 - inset) - leg_r
    _add_visual_box(spec, "table_apron_neg_x", [xs[0], 0.0, rail_z], [0.012, span_y, 0.020], "table_leg_mat")
    _add_visual_box(spec, "table_apron_pos_x", [xs[1], 0.0, rail_z], [0.012, span_y, 0.020], "table_leg_mat")
    _add_visual_box(spec, "table_apron_neg_y", [0.0, ys[0], rail_z], [span_x, 0.012, 0.020], "table_leg_mat")
    _add_visual_box(spec, "table_apron_pos_y", [0.0, ys[1], rail_z], [span_x, 0.012, 0.020], "table_leg_mat")
    _add_visual_box(spec, "table_crossbar_back", [xs[0], 0.0, 0.16], [0.014, span_y, 0.014], "table_leg_mat")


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
    if cfg.physics.cone is not None:
        spec.option.cone = (
            mujoco.mjtCone.mjCONE_ELLIPTIC
            if cfg.physics.cone == "elliptic"
            else mujoco.mjtCone.mjCONE_PYRAMIDAL
        )
    if cfg.physics.impratio is not None:
        spec.option.impratio = cfg.physics.impratio
    if cfg.physics.noslip_iterations is not None:
        spec.option.noslip_iterations = cfg.physics.noslip_iterations
    if cfg.physics.iterations is not None:
        spec.option.iterations = cfg.physics.iterations
    spec.visual.map.stiffness = cfg.viewer.drag_stiffness
    spec.visual.map.stiffnessrot = cfg.viewer.drag_stiffness_rot
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.14, 0.14, 0.15]
    spec.visual.headlight.diffuse = [0.08, 0.08, 0.08]
    spec.visual.headlight.specular = [0.02, 0.02, 0.02]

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
    if spec.material("table_mat") is not None:
        table.material = "table_mat"
    table.friction = [cfg.table.friction, 0.005, 0.0001]

    _add_table_frame(spec, cfg)

    key_light = spec.worldbody.add_light()
    key_light.name = "key_light"
    key_light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    key_light.pos = [0.6, -0.5, 2.4]
    key_light.dir = [-0.25, 0.22, -1.0]
    key_light.diffuse = [0.54, 0.52, 0.49]
    key_light.specular = [0.16, 0.16, 0.14]
    key_light.castshadow = True

    fill_light = spec.worldbody.add_light()
    fill_light.name = "fill_light"
    fill_light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill_light.pos = [-0.6, 0.8, 2.0]
    fill_light.dir = [0.28, -0.35, -1.0]
    fill_light.diffuse = [0.20, 0.22, 0.25]
    fill_light.specular = [0.03, 0.03, 0.04]
    fill_light.castshadow = False

    rim_light = spec.worldbody.add_light()
    rim_light.name = "rim_light"
    rim_light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    rim_light.pos = [-0.7, -0.2, 1.8]
    rim_light.dir = [0.45, 0.10, -0.85]
    rim_light.diffuse = [0.10, 0.10, 0.12]
    rim_light.specular = [0.06, 0.06, 0.06]
    rim_light.castshadow = False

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
