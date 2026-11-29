"""Sort-and-tidy task: generator and scorer."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from robot_agent.sim.config import resolve_path
from robot_agent.sim.objects import Catalog, load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.episode import Episode
from robot_agent.tasks.layout import ContainerSlot, place_containers, place_objects
from robot_agent.tasks.rules import HoldTimer, container_moved, in_container, on_table, resting

DEFAULT_TIDY_CONFIG = Path("configs/tasks/sort_and_tidy.yaml")


@dataclass(frozen=True)
class TidyConfig:
    """Configuration for the sort-and-tidy task."""

    n_objects: tuple[int, int]
    categories: dict[str, str]
    container_slots: dict[str, ContainerSlot]
    time_limit_base: float
    time_limit_per_item: float
    hold_s: float


@dataclass(frozen=True)
class TidyResult:
    """Live or final score for a sort-and-tidy episode."""

    success: bool
    correct: int
    wrong_bin: int
    left_on_table: int
    bins_moved: bool
    done: bool
    elapsed_s: float


def _check_keys(raw: Any, required: set[str], section: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError(f"Section '{section}' must be a mapping, got {type(raw).__name__}")
    keys = set(raw.keys())
    unknown = sorted(keys - required)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"Missing required key(s) in '{section}': {', '.join(missing)}")
    return raw


def load_tidy_config(path: str | Path | None = None) -> TidyConfig:
    """Load and validate a sort-and-tidy task YAML config."""
    cfg_path = resolve_path(DEFAULT_TIDY_CONFIG if path is None else path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    root = _check_keys(
        raw,
        {"n_objects", "categories", "container_slots", "time_limit_s", "hold_s"},
        "root",
    )

    n_obj = root["n_objects"]
    if not isinstance(n_obj, list) or len(n_obj) != 2:
        raise ValueError("Field 'n_objects' must be a list of 2 integers")

    cats_raw = root["categories"]
    if not isinstance(cats_raw, dict) or not cats_raw:
        raise ValueError("Section 'categories' must be a non-empty mapping")
    categories = {str(k): str(v) for k, v in cats_raw.items()}

    slots_raw = root["container_slots"]
    if not isinstance(slots_raw, dict) or not slots_raw:
        raise ValueError("Section 'container_slots' must be a non-empty mapping")
    slots: dict[str, ContainerSlot] = {}
    for name, slot_val in slots_raw.items():
        slot_data = _check_keys(slot_val, {"pos", "jitter"}, f"container_slots.{name}")
        pos = slot_data["pos"]
        if not isinstance(pos, list) or len(pos) != 2:
            raise ValueError(f"Field 'container_slots.{name}.pos' must be a list of 2 numbers")
        slots[str(name)] = ContainerSlot(
            pos=(float(pos[0]), float(pos[1])),
            jitter=float(slot_data["jitter"]),
        )

    for bin_name in categories.values():
        if bin_name not in slots:
            raise ValueError(f"Category target bin {bin_name!r} missing from 'container_slots'")

    tl = _check_keys(root["time_limit_s"], {"base", "per_item"}, "time_limit_s")
    return TidyConfig(
        n_objects=(int(n_obj[0]), int(n_obj[1])),
        categories=categories,
        container_slots=slots,
        time_limit_base=float(tl["base"]),
        time_limit_per_item=float(tl["per_item"]),
        hold_s=float(root["hold_s"]),
    )


def generate(
    seed: int,
    catalog: Catalog | None = None,
    task_cfg: TidyConfig | None = None,
) -> Episode:
    """Deterministically generate one sort-and-tidy episode from ``seed``."""
    cat = load_catalog() if catalog is None else catalog
    cfg = load_tidy_config() if task_cfg is None else task_cfg
    rng = random.Random(seed)

    n_objects = rng.randint(cfg.n_objects[0], cfg.n_objects[1])
    by_category: dict[str, list[str]] = {c: [] for c in sorted(cfg.categories)}
    for name in sorted(cat.objects):
        obj_cat = cat.objects[name].category
        if obj_cat in by_category:
            by_category[obj_cat].append(name)

    chosen: list[str] = []
    # Guarantee at least one object from each category.
    for obj_cat, names in by_category.items():
        if not names:
            raise ValueError(f"Catalog has no objects in category {obj_cat!r}")
        chosen.append(rng.choice(names))

    remaining = [
        name
        for names in by_category.values()
        for name in names
        if name not in chosen
    ]
    extra_needed = max(0, n_objects - len(chosen))
    chosen.extend(rng.sample(remaining, k=min(extra_needed, len(remaining))))
    rng.shuffle(chosen)

    targets = {name: cfg.categories[cat.objects[name].category] for name in chosen}
    containers = place_containers(cfg.container_slots, rng)
    objects = place_objects(chosen, cat, rng, existing=containers)

    bin_labels = {"bin_left": "left bin", "bin_right": "right bin"}
    uncountable = {"stationery", "food"}
    parts = []
    for cat_name, bin_name in cfg.categories.items():
        plural = cat_name if cat_name in uncountable else f"{cat_name}s"
        parts.append(f"{plural} in the {bin_labels.get(bin_name, bin_name)}")
    instruction = f"Tidy the table: {', '.join(parts)}."
    time_limit_s = cfg.time_limit_base + cfg.time_limit_per_item * len(chosen)

    return Episode(
        task="sort_and_tidy",
        seed=seed,
        instruction=instruction,
        items=containers + objects,
        targets=targets,
        time_limit_s=time_limit_s,
    )


def score(
    episode: Episode,
    state: PrivilegedState,
    t: float,
    *,
    catalog: Catalog | None = None,
    timer: HoldTimer | None = None,
    hold_s: float = 2.0,
) -> TidyResult:
    """Score a sort-and-tidy episode at simulated time ``t``."""
    if not isinstance(episode.targets, dict):
        raise TypeError("Sort-and-tidy episode.targets must be a dict mapping object -> bin")

    cat = load_catalog() if catalog is None else catalog
    containers = [item.name for item in episode.items if cat.is_container(item.name)]

    correct = 0
    wrong_bin = 0
    left_on_table = 0
    for obj_name, target_bin in episode.targets.items():
        if in_container(state, obj_name, target_bin, cat) and resting(state, obj_name):
            correct += 1
        elif any(in_container(state, obj_name, c, cat) for c in containers if c != target_bin):
            wrong_bin += 1
        elif on_table(state, obj_name, containers, cat):
            left_on_table += 1

    base_pos, _ = state.body_pose("base")
    bins_moved = False
    for item in episode.items:
        if cat.is_container(item.name):
            start_world = (float(base_pos[0]) + item.pos[0], float(base_pos[1]) + item.pos[1])
            if container_moved(state, item.name, start_world):
                bins_moved = True
                break

    condition = correct == len(episode.targets) and wrong_bin == 0 and left_on_table == 0
    if timer is not None:
        success = timer.update(condition, t)
    else:
        success = condition and t >= hold_s

    done = success or (t >= episode.time_limit_s)
    return TidyResult(
        success=success,
        correct=correct,
        wrong_bin=wrong_bin,
        left_on_table=left_on_table,
        bins_moved=bins_moved,
        done=done,
        elapsed_s=t,
    )


class TidyScorer:
    """Stateful wrapper around ``score`` that manages the continuous ``HoldTimer``."""

    def __init__(
        self,
        episode: Episode,
        catalog: Catalog | None = None,
        hold_s: float = 2.0,
    ) -> None:
        self.episode = episode
        self.catalog = load_catalog() if catalog is None else catalog
        self.timer = HoldTimer(hold_s=hold_s)

    def reset(self) -> None:
        """Reset the continuous hold timer."""
        self.timer.reset()

    def score(self, state: PrivilegedState, t: float) -> TidyResult:
        """Evaluate the episode at simulated time ``t``."""
        return score(self.episode, state, t, catalog=self.catalog, timer=self.timer)
