"""Typed configuration for the MuJoCo scene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from robot_agent.sim.units import JOINT_NAMES

DEFAULT_CONFIG = Path("configs/scene/default.yaml")


def repo_root() -> Path:
    """Return the repository root: the nearest parent of this file holding ``pyproject.toml``."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("Could not find the repository root (no pyproject.toml above this file)")


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path: absolute paths stay as they are; relative ones are from the repo root."""
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


@dataclass(frozen=True)
class RobotConfig:
    """Robot MJCF path and base offset on the table top."""

    model: Path
    base_pos: tuple[float, float, float]


@dataclass(frozen=True)
class TableConfig:
    """Table geometry, colour, and surface friction."""

    size: tuple[float, float]
    height: float
    thickness: float
    rgba: tuple[float, float, float, float]
    friction: float


@dataclass(frozen=True)
class BackgroundConfig:
    """Scene background style."""

    kind: str


@dataclass(frozen=True)
class CameraConfig:
    """Camera settings: either a placed scene camera or a camera inside the robot model."""

    size: tuple[int, int]
    pos: tuple[float, float, float] | None = None
    look_at: tuple[float, float, float] | None = None
    fovy: float | None = None
    name_in_model: str | None = None


@dataclass(frozen=True)
class PhysicsConfig:
    """Physics stepping settings."""

    substeps: int
    cone: str | None = None
    impratio: float | None = None
    noslip_iterations: int | None = None
    iterations: int | None = None


@dataclass(frozen=True)
class ControlConfig:
    """Control loop rate."""

    rate_hz: float


@dataclass(frozen=True)
class ViewerConfig:
    """Mouse-drag strength in the interactive viewer (MuJoCo's default is 100 and 500)."""

    drag_stiffness: float = 100.0
    drag_stiffness_rot: float = 500.0


@dataclass(frozen=True)
class SceneConfig:
    """Complete scene configuration loaded from a YAML file."""

    robot: RobotConfig
    table: TableConfig
    background: BackgroundConfig
    cameras: dict[str, CameraConfig]
    physics: PhysicsConfig
    control: ControlConfig
    renderer: str
    home_pose: dict[str, float]
    viewer: ViewerConfig = ViewerConfig()

    @property
    def timestep(self) -> float:
        """MuJoCo physics timestep in seconds."""
        return 1.0 / (self.control.rate_hz * self.physics.substeps)


def _check_keys(
    raw: Any,
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    section: str,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError(f"Section '{section}' must be a mapping, got {type(raw).__name__}")
    keys = set(raw.keys())
    unknown = sorted(keys - (required | set(optional)))
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"Missing required key(s) in '{section}': {', '.join(missing)}")
    return raw


def _as_floats(value: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"Field '{field}' must be a list of {length} numbers")
    return tuple(float(v) for v in value)


def _as_ints(value: Any, length: int, field: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"Field '{field}' must be a list of {length} integers")
    return tuple(int(v) for v in value)


def _parse_camera(name: str, raw: Any) -> CameraConfig:
    section = f"cameras.{name}"
    if not isinstance(raw, dict):
        raise TypeError(f"Section '{section}' must be a mapping, got {type(raw).__name__}")

    if "name_in_model" in raw:
        data = _check_keys(raw, required={"name_in_model", "size"}, section=section)
        w, h = _as_ints(data["size"], 2, f"{section}.size")
        return CameraConfig(size=(w, h), name_in_model=str(data["name_in_model"]))

    data = _check_keys(raw, required={"pos", "look_at", "fovy", "size"}, section=section)
    pos = _as_floats(data["pos"], 3, f"{section}.pos")
    look_at = _as_floats(data["look_at"], 3, f"{section}.look_at")
    w, h = _as_ints(data["size"], 2, f"{section}.size")
    return CameraConfig(
        size=(w, h),
        pos=(pos[0], pos[1], pos[2]),
        look_at=(look_at[0], look_at[1], look_at[2]),
        fovy=float(data["fovy"]),
    )


def _parse_home_pose(raw: Any) -> dict[str, float]:
    keys = {f"{name}.pos" for name in JOINT_NAMES}
    data = _check_keys(raw, required=keys, section="home_pose")
    return {f"{name}.pos": float(data[f"{name}.pos"]) for name in JOINT_NAMES}


def load_scene_config(path: str | Path | None = None) -> SceneConfig:
    """Load and validate a SceneConfig from a YAML file.

    With no ``path``, loads ``configs/scene/default.yaml`` from the repository root.
    Relative paths (the config path and ``robot.model``) resolve from the repository
    root, so tools work from any folder. Rejects unknown keys and missing required
    keys with a ValueError.
    """
    config_path = resolve_path(DEFAULT_CONFIG if path is None else path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _check_keys(
        raw,
        required={
            "robot",
            "table",
            "background",
            "cameras",
            "physics",
            "control",
            "renderer",
            "home_pose",
        },
        optional={"viewer"},
        section="root",
    )

    robot_raw = _check_keys(root["robot"], required={"model", "base_pos"}, section="robot")
    base_pos = _as_floats(robot_raw["base_pos"], 3, "robot.base_pos")
    robot = RobotConfig(
        model=resolve_path(str(robot_raw["model"])),
        base_pos=(base_pos[0], base_pos[1], base_pos[2]),
    )

    table_raw = _check_keys(
        root["table"],
        required={"size", "height", "thickness", "rgba", "friction"},
        section="table",
    )
    t_size = _as_floats(table_raw["size"], 2, "table.size")
    t_rgba = _as_floats(table_raw["rgba"], 4, "table.rgba")
    table = TableConfig(
        size=(t_size[0], t_size[1]),
        height=float(table_raw["height"]),
        thickness=float(table_raw["thickness"]),
        rgba=(t_rgba[0], t_rgba[1], t_rgba[2], t_rgba[3]),
        friction=float(table_raw["friction"]),
    )

    bg_raw = _check_keys(root["background"], required={"kind"}, section="background")
    background = BackgroundConfig(kind=str(bg_raw["kind"]))

    cams_raw = root["cameras"]
    if not isinstance(cams_raw, dict) or not cams_raw:
        raise ValueError("Section 'cameras' must be a non-empty mapping")
    cameras = {str(name): _parse_camera(str(name), cfg) for name, cfg in cams_raw.items()}

    phys_raw = _check_keys(
        root["physics"],
        required={"substeps"},
        optional={"cone", "impratio", "noslip_iterations", "iterations"},
        section="physics",
    )
    cone_val = phys_raw.get("cone")
    if cone_val is not None and str(cone_val) not in {"pyramidal", "elliptic"}:
        raise ValueError(f"Field 'physics.cone' must be 'pyramidal' or 'elliptic', got {cone_val!r}")
    impratio_val = phys_raw.get("impratio")
    noslip_val = phys_raw.get("noslip_iterations")
    iters_val = phys_raw.get("iterations")
    physics = PhysicsConfig(
        substeps=int(phys_raw["substeps"]),
        cone=None if cone_val is None else str(cone_val),
        impratio=None if impratio_val is None else float(impratio_val),
        noslip_iterations=None if noslip_val is None else int(noslip_val),
        iterations=None if iters_val is None else int(iters_val),
    )

    ctrl_raw = _check_keys(root["control"], required={"rate_hz"}, section="control")
    control = ControlConfig(rate_hz=float(ctrl_raw["rate_hz"]))

    viewer = ViewerConfig()
    if "viewer" in root:
        view_raw = _check_keys(
            root["viewer"],
            required={"drag_stiffness", "drag_stiffness_rot"},
            section="viewer",
        )
        viewer = ViewerConfig(
            drag_stiffness=float(view_raw["drag_stiffness"]),
            drag_stiffness_rot=float(view_raw["drag_stiffness_rot"]),
        )

    return SceneConfig(
        robot=robot,
        table=table,
        background=background,
        cameras=cameras,
        physics=physics,
        control=control,
        renderer=str(root["renderer"]),
        home_pose=_parse_home_pose(root["home_pose"]),
        viewer=viewer,
    )
