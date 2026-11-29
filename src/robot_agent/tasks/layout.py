"""Deterministic, overlap-free tabletop item placement."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from robot_agent.sim.objects import Catalog, PlacedItem


@dataclass(frozen=True)
class WorkspaceRegion:
    """Annular sector in front of the arm base where objects may be placed."""

    r_min: float = 0.12
    r_max: float = 0.30
    half_angle_rad: float = math.radians(60.0)


@dataclass(frozen=True)
class ContainerSlot:
    """Configured nominal position and uniform XY jitter for a container."""

    pos: tuple[float, float]
    jitter: float = 0.02


def place_containers(
    slots: dict[str, ContainerSlot],
    rng: random.Random,
) -> list[PlacedItem]:
    """Place each configured container near its slot with small random XY jitter."""
    placed: list[PlacedItem] = []
    for name, slot in slots.items():
        dx = rng.uniform(-slot.jitter, slot.jitter)
        dy = rng.uniform(-slot.jitter, slot.jitter)
        placed.append(PlacedItem(name=name, pos=(slot.pos[0] + dx, slot.pos[1] + dy), yaw=0.0))
    return placed


def _is_clear(
    pos: tuple[float, float],
    radius: float,
    placed: Sequence[PlacedItem],
    catalog: Catalog,
    min_gap: float,
) -> bool:
    for other in placed:
        other_r = catalog.footprint_radius(other.name)
        dist = math.hypot(pos[0] - other.pos[0], pos[1] - other.pos[1])
        if dist < radius + other_r + min_gap:
            return False
    return True


def place_objects(
    names: Sequence[str],
    catalog: Catalog,
    rng: random.Random,
    region: WorkspaceRegion = WorkspaceRegion(),
    min_gap: float = 0.015,
    existing: Sequence[PlacedItem] = (),
) -> list[PlacedItem]:
    """Place objects inside ``region`` with at least ``min_gap`` between footprints.

    Objects are placed largest-first to maximize packing reliability, then
    returned in the exact order of ``names``.
    """
    ordered = sorted(names, key=lambda n: catalog.footprint_radius(n), reverse=True)
    r_min_sq = region.r_min * region.r_min
    r_max_sq = region.r_max * region.r_max

    for _restart in range(100):
        placed_all: list[PlacedItem] = list(existing)
        by_name: dict[str, PlacedItem] = {}
        ok = True

        for name in ordered:
            radius = catalog.footprint_radius(name)
            found: PlacedItem | None = None
            for _attempt in range(400):
                r = math.sqrt(rng.uniform(r_min_sq, r_max_sq))
                theta = rng.uniform(-region.half_angle_rad, region.half_angle_rad)
                pos = (r * math.cos(theta), r * math.sin(theta))
                if _is_clear(pos, radius, placed_all, catalog, min_gap):
                    yaw = rng.uniform(-math.pi, math.pi)
                    found = PlacedItem(name=name, pos=pos, yaw=yaw)
                    break
            if found is None:
                ok = False
                break
            placed_all.append(found)
            by_name[name] = found

        if ok:
            return [by_name[name] for name in names]

    raise RuntimeError(f"Failed to place {len(names)} objects without overlap after 100 restarts")
