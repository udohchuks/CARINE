"""Order packing task: generator and scorer."""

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
from robot_agent.tasks.rules import HoldTimer, container_moved, in_container, resting

DEFAULT_PACKING_CONFIG = Path("configs/tasks/order_packing.yaml")


@dataclass(frozen=True)
class PackingConfig:
    """Configuration for the order-packing task."""

    n_targets: tuple[int, int]
    n_distractors: tuple[int, int]
    container_slots: dict[str, ContainerSlot]
    time_limit_base: float
    time_limit_per_item: float
    hold_s: float


@dataclass(frozen=True)
class PackingResult:
    """Live or final score for an order-packing episode."""

    success: bool
    items_correct: int
    wrong_items: int
    missing: int
    box_moved: bool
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


def load_packing_config(path: str | Path | None = None) -> PackingConfig:
    """Load and validate an order-packing task YAML config."""
    cfg_path = resolve_path(DEFAULT_PACKING_CONFIG if path is None else path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    root = _check_keys(
        raw,
        {"n_targets", "n_distractors", "container_slots", "time_limit_s", "hold_s"},
        "root",
    )

    nt = root["n_targets"]
    nd = root["n_distractors"]
    if not isinstance(nt, list) or len(nt) != 2:
        raise ValueError("Field 'n_targets' must be a list of 2 integers")
    if not isinstance(nd, list) or len(nd) != 2:
        raise ValueError("Field 'n_distractors' must be a list of 2 integers")

    slots_raw = root["container_slots"]
    if not isinstance(slots_raw, dict) or "box" not in slots_raw:
        raise ValueError("Section 'container_slots' must define a 'box' slot")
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

    tl = _check_keys(root["time_limit_s"], {"base", "per_item"}, "time_limit_s")
    return PackingConfig(
        n_targets=(int(nt[0]), int(nt[1])),
        n_distractors=(int(nd[0]), int(nd[1])),
        container_slots=slots,
        time_limit_base=float(tl["base"]),
        time_limit_per_item=float(tl["per_item"]),
        hold_s=float(root["hold_s"]),
    )


def _format_item_list(names: list[str]) -> str:
    labels = [f"the {name.replace('_', ' ')}" for name in names]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + f" and {labels[-1]}"


def generate(
    seed: int,
    catalog: Catalog | None = None,
    task_cfg: PackingConfig | None = None,
) -> Episode:
    """Deterministically generate one order-packing episode from ``seed``."""
    cat = load_catalog() if catalog is None else catalog
    cfg = load_packing_config() if task_cfg is None else task_cfg
    rng = random.Random(seed)

    all_names = sorted(cat.objects.keys())
    n_targets = rng.randint(cfg.n_targets[0], cfg.n_targets[1])
    targets = rng.sample(all_names, k=n_targets)

    target_set = set(targets)
    target_colours = {cat.objects[n].colour for n in targets}
    target_categories = {cat.objects[n].category for n in targets}

    remaining = [n for n in all_names if n not in target_set]
    same_colour = [n for n in remaining if cat.objects[n].colour in target_colours]
    same_category = [
        n
        for n in remaining
        if n not in same_colour and cat.objects[n].category in target_categories
    ]
    rng.shuffle(same_colour)
    rng.shuffle(same_category)
    look_alikes = same_colour + same_category

    n_distractors = min(rng.randint(cfg.n_distractors[0], cfg.n_distractors[1]), len(look_alikes))
    distractors = look_alikes[:n_distractors]

    containers = place_containers(cfg.container_slots, rng)
    objects = place_objects(targets + distractors, cat, rng, existing=containers)

    instruction = f"Pack {_format_item_list(targets)} into the box."
    time_limit_s = cfg.time_limit_base + cfg.time_limit_per_item * len(targets)

    return Episode(
        task="order_packing",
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
) -> PackingResult:
    """Score an order-packing episode at simulated time ``t``."""
    if not isinstance(episode.targets, list):
        raise TypeError("Order-packing episode.targets must be a list of object names")

    cat = load_catalog() if catalog is None else catalog
    target_set = set(episode.targets)
    non_targets = [
        item.name
        for item in episode.items
        if not cat.is_container(item.name) and item.name not in target_set
    ]

    items_correct = sum(
        1
        for name in episode.targets
        if in_container(state, name, "box", cat) and resting(state, name)
    )
    wrong_items = sum(1 for name in non_targets if in_container(state, name, "box", cat))
    missing = len(episode.targets) - items_correct

    base_pos, _ = state.body_pose("base")
    box_item = next(item for item in episode.items if item.name == "box")
    box_start_world = (float(base_pos[0]) + box_item.pos[0], float(base_pos[1]) + box_item.pos[1])
    moved = container_moved(state, "box", box_start_world)

    condition = items_correct == len(episode.targets) and wrong_items == 0
    if timer is not None:
        success = timer.update(condition, t)
    else:
        success = condition and t >= hold_s

    done = success or (t >= episode.time_limit_s)
    return PackingResult(
        success=success,
        items_correct=items_correct,
        wrong_items=wrong_items,
        missing=missing,
        box_moved=moved,
        done=done,
        elapsed_s=t,
    )


class PackingScorer:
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

    def score(self, state: PrivilegedState, t: float) -> PackingResult:
        """Evaluate the episode at simulated time ``t``."""
        return score(self.episode, state, t, catalog=self.catalog, timer=self.timer)
