"""Open an order-kitting or sort-and-tidy episode in the MuJoCo viewer with live scoring."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

from robot_agent.leaders.teacher import PrivilegedTeacher, load_teacher_config, make_tool_ik
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import Catalog, PlacedItem, filter_catalog, load_catalog
from robot_agent.sim.scene import SUPPORTED_BACKGROUNDS
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks import kitting, tidy
from robot_agent.tasks.disturbances import (
    AddDistractorMidway,
    Disturbance,
    DropFromGripper,
    MoveDuringGrasp,
    park_spare_item,
    teleport_body,
)
from robot_agent.tasks.episode import Episode, read_jsonl
from robot_agent.tools.viewer_delay import add_start_delay_arg, hold_before_start

PLACE_AT_S = 1.0  # simulated time at which --place moves objects
PLACE_SPACING_M = 0.035  # spacing between objects dropped into the same container
PLACE_DROP_HEIGHT_M = 0.08  # height above the container's origin to drop from


def _parse_place(text: str | None, episode: Episode, catalog: Catalog) -> list[tuple[str, str]]:
    """Parse ``obj=container,obj=container`` into checked (object, container) pairs."""
    if not text:
        return []
    names = {item.name for item in episode.items}
    pairs: list[tuple[str, str]] = []
    for part in text.split(","):
        obj, sep, container = part.strip().partition("=")
        if not sep or obj not in names or container not in names:
            raise SystemExit(f"--place: '{part}' must be object=container, both in this episode")
        if catalog.is_container(obj) or not catalog.is_container(container):
            raise SystemExit(f"--place: '{part}' must move an object into a container")
        pairs.append((obj, container))
    return pairs


def _place_objects(
    follower: SimFollower, state: PrivilegedState, pairs: list[tuple[str, str]]
) -> None:
    """Drop each object just above its container, spread so they do not overlap."""
    per_container: dict[str, list[str]] = {}
    for obj, container in pairs:
        per_container.setdefault(container, []).append(obj)
    for container, objs in per_container.items():
        c_pos, _ = state.body_pose(container)
        for i, obj in enumerate(objs):
            dx = (i - (len(objs) - 1) / 2.0) * PLACE_SPACING_M
            target = (c_pos[0] + dx, c_pos[1], c_pos[2] + PLACE_DROP_HEIGHT_M)
            teleport_body(follower, obj, target)


def _load_episode(args: argparse.Namespace, catalog: Catalog) -> Episode:
    if args.episode_file is not None:
        episodes = read_jsonl(args.episode_file)
        if not (0 <= args.index < len(episodes)):
            raise IndexError(
                f"--index {args.index} out of range for {len(episodes)} episodes in {args.episode_file}"
            )
        return episodes[args.index]

    if args.task is None:
        raise SystemExit("Provide either --task (with --seed) or --episode-file (with --index).")
    if args.task == "order_kitting":
        return kitting.generate(args.seed, catalog=catalog)
    return tidy.generate(args.seed, catalog=catalog)


def _first_target(episode: Episode) -> str:
    if isinstance(episode.targets, list):
        return episode.targets[0]
    return next(iter(episode.targets))


def _setup_disturbance(
    kind: str,
    episode: Episode,
    catalog: Catalog,
) -> tuple[list[PlacedItem], Disturbance | None]:
    items = list(episode.items)
    if kind == "none":
        return items, None
    if kind == "move":
        return items, MoveDuringGrasp(target=_first_target(episode), seed=episode.seed)
    if kind == "drop":
        return items, DropFromGripper(
            target=_first_target(episode), catalog=catalog, seed=episode.seed
        )
    if kind == "add":
        items_with_spare, spare_name = park_spare_item(episode, catalog, seed=episode.seed)
        hook = AddDistractorMidway(
            spare_name=spare_name,
            catalog=catalog,
            trigger_s=0.4 * episode.time_limit_s,
            seed=episode.seed,
        )
        return items_with_spare, hook
    raise ValueError(f"Unknown disturbance kind: {kind!r}")


def _format_score(episode: Episode, result: kitting.KittingResult | tidy.TidyResult) -> str:
    if isinstance(result, kitting.KittingResult):
        total = len(episode.targets)
        moved = "yes" if result.box_moved else "no"
        status = "  SUCCESS" if result.success else ("  TIMEOUT" if result.done else "")
        return (
            f"t={result.elapsed_s:5.1f}s  "
            f"correct {result.items_correct}/{total}  "
            f"wrong {result.wrong_items}  "
            f"box_moved {moved}{status}"
        )
    total = len(episode.targets)
    moved = "yes" if result.bins_moved else "no"
    status = "  SUCCESS" if result.success else ("  TIMEOUT" if result.done else "")
    return (
        f"t={result.elapsed_s:5.1f}s  "
        f"correct {result.correct}/{total}  "
        f"wrong_bin {result.wrong_bin}  "
        f"on_table {result.left_on_table}  "
        f"bins_moved {moved}{status}"
    )


def main(argv: list[str] | None = None) -> None:
    """Launch the passive MuJoCo viewer on a task episode with live terminal scoring."""
    parser = argparse.ArgumentParser(description="View a task episode with live scoring.")
    parser.add_argument(
        "--task",
        choices=("order_kitting", "sort_and_tidy"),
        default=None,
        help="Task to generate on the fly (used with --seed).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Episode seed (default: 0).")
    parser.add_argument(
        "--episode-file",
        default=None,
        help="Optional JSONL episode file (used with --index).",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Zero-based index inside --episode-file (default: 0).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the scene YAML config (default: configs/scene/default.yaml).",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Path to the object catalog YAML (default: configs/objects/catalog.yaml).",
    )
    parser.add_argument(
        "--objects",
        default=None,
        help="Optional comma-separated subset of catalog objects to sample from.",
    )
    parser.add_argument(
        "--background",
        choices=SUPPORTED_BACKGROUNDS,
        default=None,
        help="Override scene background kind (lab_room, studio, generic_grey).",
    )
    parser.add_argument(
        "--leader",
        choices=("hold", "teacher"),
        default="hold",
        help="Who drives the arm: 'hold' keeps ready pose; 'teacher' solves the task (default: hold).",
    )
    parser.add_argument(
        "--disturbance",
        choices=("none", "move", "drop", "add"),
        default="none",
        help="Optional disturbance hook to enable (default: none).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional stop time in seconds (default: run until the viewer window closes).",
    )
    parser.add_argument(
        "--place",
        default=None,
        help=(
            "Move objects into containers without the mouse, 1 s after the start. "
            "Format: object=container,object=container (for example white_die=box)."
        ),
    )
    add_start_delay_arg(parser)
    args = parser.parse_args(argv)

    scene_cfg = load_scene_config(args.config)
    if args.background is not None:
        scene_cfg = replace(scene_cfg, background=replace(scene_cfg.background, kind=args.background))
    catalog = load_catalog(args.catalog)
    if args.objects:
        only = [p.strip() for p in args.objects.split(",") if p.strip()]
        catalog = filter_catalog(catalog, only)
    episode = _load_episode(args, catalog)
    place_pairs = _parse_place(args.place, episode, catalog)
    items, disturbance = _setup_disturbance(args.disturbance, episode, catalog)
    objects = [item.name for item in episode.items if not catalog.is_container(item.name)]

    print(f"Task: {episode.task} (seed={episode.seed}, time_limit={episode.time_limit_s:.1f}s)")
    print(f"Instruction: {episode.instruction}")
    print(f"Objects: {', '.join(objects)}")
    if args.leader == "hold":
        print("Tip: rerun with --leader teacher to watch the arm solve the task,")
        print("     or --place object=container,... to move objects without the arm.")

    follower = SimFollower(scene_cfg, items=items, catalog=catalog)
    state = PrivilegedState(follower.model, follower.data)

    teacher: PrivilegedTeacher | None = None
    if args.leader == "teacher":
        teacher_cfg = load_teacher_config()
        ik = make_tool_ik(follower.model, teacher_cfg)

        def _on_phase(t: float, obj: str, phase: str) -> None:
            print(f"[t={t:5.1f}s] {obj}: {phase}")

        teacher = PrivilegedTeacher(
            scene_cfg,
            episode,
            catalog,
            state,
            ik,
            teacher_cfg=teacher_cfg,
            gripper_range=follower.gripper_range,
            on_phase=_on_phase,
        )

    scorer: kitting.KittingScorer | tidy.TidyScorer
    if episode.task == "order_kitting":
        hold_s = kitting.load_kitting_config().hold_s
        scorer = kitting.KittingScorer(episode, catalog=catalog, hold_s=hold_s)
    else:
        hold_s = tidy.load_tidy_config().hold_s
        scorer = tidy.TidyScorer(episode, catalog=catalog, hold_s=hold_s)

    dt = 1.0 / scene_cfg.control.rate_hz
    tick = 0
    next_print_s = 0.0

    try:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(follower.model, follower.data) as viewer:
            if not hold_before_start(viewer, args.start_delay):
                return
            start = time.perf_counter()
            while viewer.is_running():
                sim_t = tick * dt
                if args.duration is not None and sim_t >= args.duration:
                    break

                action = scene_cfg.home_pose if teacher is None else teacher.get_action(sim_t)
                follower.send_action(action)
                follower.step()
                if place_pairs and sim_t >= PLACE_AT_S:
                    with viewer.lock():
                        _place_objects(follower, state, place_pairs)
                    print(f"[t={sim_t:5.1f}s] Placed: {args.place}")
                    place_pairs = []
                if disturbance is not None and disturbance.maybe_apply(follower, state, sim_t):
                    print(f"[t={sim_t:5.1f}s] Disturbance '{args.disturbance}' triggered!")

                result = scorer.score(state, sim_t)
                if sim_t >= next_print_s:
                    print(_format_score(episode, result))
                    next_print_s += 1.0

                viewer.sync()
                tick += 1
                remaining = (tick * dt) - (time.perf_counter() - start)
                if remaining > 0.0:
                    time.sleep(remaining)
    finally:
        follower.close()


if __name__ == "__main__":
    main()
