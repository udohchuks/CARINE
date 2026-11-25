"""Object and container catalog, placement records, and MuJoCo MjSpec builders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import yaml

from robot_agent.sim.config import resolve_path

DEFAULT_CATALOG = Path("configs/objects/catalog.yaml")

_SHAPE_SIZE_LEN: dict[str, int] = {
    "box": 3,
    "cylinder": 2,
    "sphere": 1,
}


@dataclass(frozen=True)
class ObjectSpec:
    """Catalog definition for one manipulable tabletop object."""

    name: str
    category: str
    colour: str
    shape: str
    size: tuple[float, ...]
    mass: float
    friction: float
    rgba: tuple[float, float, float, float]
    horizontal: bool = False

    def resting_z_offset(self) -> float:
        """Height from the table top to this object's centre when resting flat."""
        if self.shape == "box":
            return self.size[2] / 2.0
        if self.shape == "cylinder":
            return self.size[0] if self.horizontal else self.size[1] / 2.0
        if self.shape == "sphere":
            return self.size[0]
        raise ValueError(f"Unsupported object shape: {self.shape!r}")

    def footprint_radius(self) -> float:
        """Half of the object's longest horizontal side, used for overlap checks."""
        if self.shape == "box":
            return max(self.size[0], self.size[1]) / 2.0
        if self.shape == "cylinder":
            return self.size[1] / 2.0 if self.horizontal else self.size[0]
        if self.shape == "sphere":
            return self.size[0]
        raise ValueError(f"Unsupported object shape: {self.shape!r}")


@dataclass(frozen=True)
class ContainerSpec:
    """Catalog definition for an open-top container (floor + 4 walls)."""

    name: str
    inner_size: tuple[float, float, float]
    wall: float
    mass: float
    colour: str
    rgba: tuple[float, float, float, float]
    friction: float = 0.8

    @property
    def outer_size(self) -> tuple[float, float, float]:
        """Outer (x, y, z) dimensions in metres including walls and floor."""
        ix, iy, iz = self.inner_size
        w = self.wall
        return (ix + 2.0 * w, iy + 2.0 * w, iz + w)

    def footprint_radius(self) -> float:
        """Radius of the bounding circle around the container's outer base."""
        ox, oy, _ = self.outer_size
        return math.hypot(ox / 2.0, oy / 2.0)


@dataclass(frozen=True)
class Catalog:
    """Loaded collection of objects and containers."""

    objects: dict[str, ObjectSpec]
    containers: dict[str, ContainerSpec]

    def is_container(self, name: str) -> bool:
        """Return True if ``name`` is a container in this catalog."""
        return name in self.containers

    def footprint_radius(self, name: str) -> float:
        """Return the horizontal footprint radius for any object or container."""
        if name in self.objects:
            return self.objects[name].footprint_radius()
        if name in self.containers:
            return self.containers[name].footprint_radius()
        raise KeyError(f"Unknown catalog item: {name!r}")

    def resting_z_offset(self, name: str) -> float:
        """Return the body-origin height above the table top when resting."""
        if name in self.objects:
            return self.objects[name].resting_z_offset()
        if name in self.containers:
            return 0.0
        raise KeyError(f"Unknown catalog item: {name!r}")


@dataclass(frozen=True)
class PlacedItem:
    """One object or container placed on the table relative to the arm base."""

    name: str
    pos: tuple[float, float]
    yaw: float = 0.0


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


def _parse_object(name: str, raw: Any) -> ObjectSpec:
    section = f"objects.{name}"
    data = _check_keys(
        raw,
        required={"category", "colour", "shape", "size", "mass", "friction", "rgba"},
        optional={"horizontal"},
        section=section,
    )
    shape = str(data["shape"])
    if shape not in _SHAPE_SIZE_LEN:
        raise ValueError(f"Unsupported shape {shape!r} in '{section}'")
    size = _as_floats(data["size"], _SHAPE_SIZE_LEN[shape], f"{section}.size")
    rgba = _as_floats(data["rgba"], 4, f"{section}.rgba")
    return ObjectSpec(
        name=name,
        category=str(data["category"]),
        colour=str(data["colour"]),
        shape=shape,
        size=size,
        mass=float(data["mass"]),
        friction=float(data["friction"]),
        rgba=(rgba[0], rgba[1], rgba[2], rgba[3]),
        horizontal=bool(data.get("horizontal", False)),
    )


def _parse_container(name: str, raw: Any) -> ContainerSpec:
    section = f"containers.{name}"
    data = _check_keys(
        raw,
        required={"inner_size", "wall", "mass", "colour", "rgba"},
        optional={"friction"},
        section=section,
    )
    inner = _as_floats(data["inner_size"], 3, f"{section}.inner_size")
    rgba = _as_floats(data["rgba"], 4, f"{section}.rgba")
    return ContainerSpec(
        name=name,
        inner_size=(inner[0], inner[1], inner[2]),
        wall=float(data["wall"]),
        mass=float(data["mass"]),
        colour=str(data["colour"]),
        rgba=(rgba[0], rgba[1], rgba[2], rgba[3]),
        friction=float(data.get("friction", 0.8)),
    )


def load_catalog(path: str | Path | None = None) -> Catalog:
    """Load and validate the object and container catalog from YAML."""
    catalog_path = resolve_path(DEFAULT_CATALOG if path is None else path)
    raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    root = _check_keys(raw, required={"objects", "containers"}, section="root")

    obj_raw = root["objects"]
    if not isinstance(obj_raw, dict) or not obj_raw:
        raise ValueError("Section 'objects' must be a non-empty mapping")
    objects = {str(k): _parse_object(str(k), v) for k, v in obj_raw.items()}

    cont_raw = root["containers"]
    if not isinstance(cont_raw, dict) or not cont_raw:
        raise ValueError("Section 'containers' must be a non-empty mapping")
    containers = {str(k): _parse_container(str(k), v) for k, v in cont_raw.items()}

    overlap = set(objects) & set(containers)
    if overlap:
        raise ValueError(f"Duplicate names in objects and containers: {sorted(overlap)}")
    return Catalog(objects=objects, containers=containers)


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def _add_object_body(
    spec: mujoco.MjSpec,
    obj: ObjectSpec,
    pos_xy: tuple[float, float],
    yaw: float,
    table_top_z: float,
) -> None:
    body = spec.worldbody.add_body()
    body.name = obj.name
    body.pos = [pos_xy[0], pos_xy[1], table_top_z + obj.resting_z_offset()]
    body.quat = _yaw_quat(yaw)
    body.add_freejoint(name=f"{obj.name}_freejoint")

    geom = body.add_geom()
    geom.name = f"{obj.name}_geom"
    geom.mass = obj.mass
    geom.rgba = list(obj.rgba)
    geom.friction = [obj.friction, 0.005, 0.002]
    geom.condim = 6

    if obj.shape == "box":
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [obj.size[0] / 2.0, obj.size[1] / 2.0, obj.size[2] / 2.0]
    elif obj.shape == "cylinder":
        geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        geom.size = [obj.size[0], obj.size[1] / 2.0, 0.0]
        if obj.horizontal:
            # Rotate local +Z onto local +X so the cylinder lies on its side.
            half = math.sqrt(0.5)
            geom.quat = [half, 0.0, half, 0.0]
    elif obj.shape == "sphere":
        geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        geom.size = [obj.size[0], 0.0, 0.0]
    else:
        raise ValueError(f"Unsupported object shape: {obj.shape!r}")


def _add_container_body(
    spec: mujoco.MjSpec,
    cont: ContainerSpec,
    pos_xy: tuple[float, float],
    yaw: float,
    table_top_z: float,
) -> None:
    body = spec.worldbody.add_body()
    body.name = cont.name
    body.pos = [pos_xy[0], pos_xy[1], table_top_z]
    body.quat = _yaw_quat(yaw)
    body.add_freejoint(name=f"{cont.name}_freejoint")

    ix, iy, iz = cont.inner_size
    w = cont.wall
    ox, oy, _ = cont.outer_size
    part_mass = cont.mass / 5.0

    parts: tuple[tuple[str, list[float], list[float]], ...] = (
        ("floor", [0.0, 0.0, w / 2.0], [ox / 2.0, oy / 2.0, w / 2.0]),
        ("wall_pos_x", [(ix + w) / 2.0, 0.0, w + iz / 2.0], [w / 2.0, oy / 2.0, iz / 2.0]),
        ("wall_neg_x", [-(ix + w) / 2.0, 0.0, w + iz / 2.0], [w / 2.0, oy / 2.0, iz / 2.0]),
        ("wall_pos_y", [0.0, (iy + w) / 2.0, w + iz / 2.0], [ix / 2.0, w / 2.0, iz / 2.0]),
        ("wall_neg_y", [0.0, -(iy + w) / 2.0, w + iz / 2.0], [ix / 2.0, w / 2.0, iz / 2.0]),
    )
    for suffix, pos, half_size in parts:
        geom = body.add_geom()
        geom.name = f"{cont.name}_{suffix}"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.pos = pos
        geom.size = half_size
        geom.mass = part_mass
        geom.rgba = list(cont.rgba)
        geom.friction = [cont.friction, 0.005, 0.0001]


def add_items(
    spec: mujoco.MjSpec,
    catalog: Catalog,
    items: list[PlacedItem],
    table_top_z: float,
    base_xy: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Add placed objects and containers to ``spec`` as free bodies resting on the table."""
    seen: set[str] = set()
    for item in items:
        if item.name in seen:
            raise ValueError(f"Duplicate placed item name: {item.name!r}")
        seen.add(item.name)

        world_xy = (base_xy[0] + item.pos[0], base_xy[1] + item.pos[1])
        if item.name in catalog.objects:
            _add_object_body(spec, catalog.objects[item.name], world_xy, item.yaw, table_top_z)
        elif item.name in catalog.containers:
            _add_container_body(
                spec, catalog.containers[item.name], world_xy, item.yaw, table_top_z
            )
        else:
            raise KeyError(f"Placed item {item.name!r} is not in the catalog")
