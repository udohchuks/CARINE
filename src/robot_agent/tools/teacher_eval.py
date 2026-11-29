"""Evaluate the privileged teacher over many episodes without opening a viewer window."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robot_agent.leaders.teacher import PrivilegedTeacher, load_teacher_config, make_tool_ik
from robot_agent.sim.config import load_scene_config, resolve_path
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import Catalog, PlacedItem, load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks import kitting, tidy
from robot_agent.tasks.disturbances import (
    AddDistractorMidway,
    Disturbance,
    DropFromGripper,
    MoveDuringGrasp,
    park_spare_item,
)
from robot_agent.tasks.episode import Episode


class _NoOpRenderer:
    """Stub renderer so headless evaluation skips OpenGL context creation."""

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return np.zeros((1, 1, 3), dtype=np.uint8)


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


def _failure_reason(
    result: kitting.KittingResult | tidy.TidyResult,
    skipped: dict[str, str],
) -> str | None:
    if result.success:
        return None
    if skipped:
        first_reason = next(iter(skipped.values()))
        return first_reason
    if isinstance(result, kitting.KittingResult):
        if result.wrong_items > 0:
            return "wrong item in box"
        if result.missing > 0:
            return f"missing {result.missing} item(s)"
        return "timeout"
    if result.wrong_bin > 0:
        return "item in wrong bin"
    if result.left_on_table > 0:
        return f"{result.left_on_table} item(s) left on table"
    return "timeout"


def evaluate(
    task: str,
    n: int,
    seed_start: int = 0,
    disturbance: str = "none",
    scene_config_path: str | None = None,
) -> dict[str, Any]:
    """Run ``n`` headless episodes and return a structured evaluation report."""
    scene_cfg = load_scene_config(scene_config_path)
    catalog = load_catalog()
    teacher_cfg = load_teacher_config()
    dt = 1.0 / scene_cfg.control.rate_hz

    kitting_cfg = kitting.load_kitting_config() if task == "order_kitting" else None
    tidy_cfg = tidy.load_tidy_config() if task == "sort_and_tidy" else None

    records: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()

    for seed in range(seed_start, seed_start + n):
        if task == "order_kitting":
            assert kitting_cfg is not None
            episode = kitting.generate(seed, catalog=catalog, task_cfg=kitting_cfg)
            scorer: kitting.KittingScorer | tidy.TidyScorer = kitting.KittingScorer(
                episode, catalog=catalog, hold_s=kitting_cfg.hold_s
            )
        else:
            assert tidy_cfg is not None
            episode = tidy.generate(seed, catalog=catalog, task_cfg=tidy_cfg)
            scorer = tidy.TidyScorer(episode, catalog=catalog, hold_s=tidy_cfg.hold_s)

        items, hook = _setup_disturbance(disturbance, episode, catalog)
        follower = SimFollower(
            scene_cfg, items=items, catalog=catalog, renderer_override=_NoOpRenderer()
        )
        state = PrivilegedState(follower.model, follower.data)
        ik = make_tool_ik(follower.model, teacher_cfg)
        teacher = PrivilegedTeacher(
            scene_cfg,
            episode,
            catalog,
            state,
            ik,
            teacher_cfg=teacher_cfg,
            gripper_range=follower.gripper_range,
        )

        max_ticks = int(episode.time_limit_s / dt) + 1
        result = scorer.score(state, 0.0)
        for tick in range(max_ticks):
            sim_t = tick * dt
            follower.send_action(teacher.get_action(sim_t))
            follower.step()
            if hook is not None:
                hook.maybe_apply(follower, state, sim_t)
            result = scorer.score(state, sim_t)
            if result.done:
                break

        reason = _failure_reason(result, teacher.skipped)
        if reason is not None:
            reasons[reason] += 1

        records.append(
            {
                "seed": seed,
                "success": result.success,
                "elapsed_s": round(result.elapsed_s, 2),
                "failure_reason": reason,
                "skipped": teacher.skipped,
            }
        )
        status = "PASS" if result.success else f"FAIL ({reason})"
        print(f"seed={seed:5d}  {status:38s}  t={result.elapsed_s:5.1f}s")

    n_success = sum(1 for r in records if r["success"])
    mean_time = sum(r["elapsed_s"] for r in records) / len(records) if records else 0.0
    summary = {
        "task": task,
        "seed_start": seed_start,
        "n": n,
        "disturbance": disturbance,
        "successes": n_success,
        "success_rate": n_success / n if n > 0 else 0.0,
        "mean_time_s": round(mean_time, 2),
        "failure_reasons": dict(reasons.most_common()),
        "episodes": records,
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``teacher-eval``."""
    parser = argparse.ArgumentParser(description="Evaluate the privileged teacher headlessly.")
    parser.add_argument(
        "--task",
        required=True,
        choices=("order_kitting", "sort_and_tidy"),
        help="Task to evaluate.",
    )
    parser.add_argument("--n", type=int, default=50, help="Number of episodes (default: 50).")
    parser.add_argument("--seed-start", type=int, default=0, help="First seed (default: 0).")
    parser.add_argument(
        "--disturbance",
        choices=("none", "move", "drop", "add"),
        default="none",
        help="Disturbance hook to enable (default: none).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional scene YAML config path.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path (default: outputs/teacher_eval/<task>_<seed_start>_<n>.json).",
    )
    args = parser.parse_args(argv)

    report = evaluate(
        task=args.task,
        n=args.n,
        seed_start=args.seed_start,
        disturbance=args.disturbance,
        scene_config_path=args.config,
    )

    if args.out is None:
        out_dir = resolve_path("outputs/teacher_eval")
        out_path = out_dir / f"{args.task}_{args.seed_start}_{args.n}.json"
    else:
        out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n--- Summary ---")
    print(
        f"Task: {report['task']}  disturbance: {report['disturbance']}  "
        f"success: {report['successes']}/{report['n']} ({report['success_rate'] * 100:.1f}%)  "
        f"mean_time: {report['mean_time_s']:.1f}s"
    )
    if report["failure_reasons"]:
        print(f"Failure reasons: {report['failure_reasons']}")
    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
