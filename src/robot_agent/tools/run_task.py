"""Run a task episode headlessly (no MuJoCo window), with optional Rerun streaming or recording."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from robot_agent.tools.check_render import configure_gl


class _NullRenderer:
    """No-op renderer used when neither ``--rerun`` nor ``--save`` needs camera pixels."""

    def render(self, data: Any, camera: str) -> Any:
        raise RuntimeError("_NullRenderer should not be called when cameras are disabled")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a task episode headlessly with optional Rerun live streaming."
    )
    parser.add_argument(
        "--task",
        choices=("order_packing", "sort_and_tidy"),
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
        choices=("generic_grey", "lab_room", "studio"),
        default=None,
        help="Override scene background kind (lab_room, studio, generic_grey).",
    )
    parser.add_argument(
        "--leader",
        choices=("hold", "teacher", "smolvla", "deepseek_smolvla"),
        default="teacher",
        help=(
            "Who drives the arm: 'teacher' (privileged IK), 'smolvla' (System 1 VLA), "
            "'deepseek_smolvla' (DeepSeek System 2 + SmolVLA), or 'hold' (default: teacher)."
        ),
    )
    parser.add_argument(
        "--smolvla-config",
        default=None,
        help="Optional SmolVLA YAML config (default: configs/vla/smolvla.yaml).",
    )
    parser.add_argument(
        "--smolvla-model",
        default=None,
        help="Override SmolVLA model ID or local checkpoint path (default: lerobot/smolvla_base).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default=None,
        help="Override compute device for SmolVLA (default: from config / auto).",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
        help="Override autocast precision for SmolVLA (default: from config / auto).",
    )
    parser.add_argument(
        "--deepseek-model",
        default=None,
        help="Override DeepSeek model name (default: DEEPSEEK_MODEL env or deepseek-chat).",
    )
    parser.add_argument(
        "--replan-interval",
        type=float,
        default=6.0,
        help="Seconds between DeepSeek System 2 replan calls (default: 6.0).",
    )
    parser.add_argument(
        "--disturbance",
        choices=("none", "move", "drop", "add"),
        default="none",
        help="Optional disturbance hook to enable (default: none).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=120.0,
        help="Hard cap on simulated episode duration in seconds (default: 120).",
    )
    parser.add_argument(
        "--gl",
        choices=("auto", "egl", "osmesa", "glfw"),
        default="auto",
        help="MuJoCo OpenGL backend when rendering cameras (default: auto).",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Stream cameras, joints, score, and phase live to the Rerun web viewer.",
    )
    parser.add_argument(
        "--rerun-port",
        type=int,
        default=9090,
        help="HTTP port for the Rerun web viewer (default: 9090).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save a Rerun .rrd recording (nothing is saved unless given).",
    )
    return parser


def run_episode_cli(argv: list[str] | None = None) -> int:
    """Execute one headless episode and return exit code 0 on SUCCESS, 1 otherwise."""
    args = _build_parser().parse_args(argv)
    uses_vla = args.leader in ("smolvla", "deepseek_smolvla")
    need_rerun = bool(args.rerun or args.save is not None)
    need_cameras = bool(need_rerun or uses_vla)

    if need_cameras:
        configure_gl(args.gl)

    # Deferred imports so MUJOCO_GL is set before mujoco initializes.
    from robot_agent.leaders.teacher import PrivilegedTeacher, load_teacher_config, make_tool_ik
    from robot_agent.sim.config import load_scene_config
    from robot_agent.sim.follower import SimFollower
    from robot_agent.sim.objects import filter_catalog, load_catalog
    from robot_agent.sim.state import PrivilegedState
    from robot_agent.tasks import packing, tidy
    from robot_agent.tools.view_task import _format_score, _load_episode, _setup_disturbance

    rerun_stream: Any = None
    if need_rerun:
        from robot_agent.viz.rerun_view import RerunStream, rerun_available

        if not rerun_available():
            print(
                "Rerun is not installed. Install the viz extra first:\n"
                "  uv sync --extra sim --extra dev --extra viz",
                file=sys.stderr,
            )
            return 1

    scene_cfg = load_scene_config(args.config)
    if args.background is not None:
        scene_cfg = replace(scene_cfg, background=replace(scene_cfg.background, kind=args.background))
    catalog = load_catalog(args.catalog)
    if args.objects:
        only = [p.strip() for p in args.objects.split(",") if p.strip()]
        catalog = filter_catalog(catalog, only)

    episode = _load_episode(args, catalog)
    items, disturbance = _setup_disturbance(args.disturbance, episode, catalog)
    objects = [item.name for item in episode.items if not catalog.is_container(item.name)]

    print(f"Task: {episode.task} (seed={episode.seed}, time_limit={episode.time_limit_s:.1f}s)")
    print(f"Instruction: {episode.instruction}")
    print(f"Objects: {', '.join(objects)}")

    renderer_override = None if need_cameras else _NullRenderer()
    follower = SimFollower(scene_cfg, items=items, catalog=catalog, renderer_override=renderer_override)
    state = PrivilegedState(follower.model, follower.data)

    # Cache the rendered observation per tick so SmolVLA and Rerun never render twice.
    tick_obs_cache: dict[str, Any] = {}

    def _get_tick_obs() -> dict[str, Any]:
        if not tick_obs_cache:
            tick_obs_cache.update(follower.get_observation())
        return tick_obs_cache

    last_phase = args.leader

    def _on_phase(t: float, obj: str, phase: str) -> None:
        nonlocal last_phase
        last_phase = f"{obj}: {phase}"
        print(f"[t={t:5.1f}s] {last_phase}", flush=True)

    leader: Any = None
    try:
        if args.leader == "teacher":
            teacher_cfg = load_teacher_config()
            ik = make_tool_ik(follower.model, teacher_cfg)
            leader = PrivilegedTeacher(
                scene_cfg,
                episode,
                catalog,
                state,
                ik,
                teacher_cfg=teacher_cfg,
                gripper_range=follower.gripper_range,
                on_phase=_on_phase,
            )
        elif uses_vla:
            from robot_agent.leaders.smolvla import SmolVLALeader, load_smolvla_config

            vla_cfg = load_smolvla_config(args.smolvla_config)
            if args.smolvla_model is not None:
                vla_cfg = replace(vla_cfg, model_id=args.smolvla_model)
            if args.device is not None:
                vla_cfg = replace(vla_cfg, device=args.device)
            if args.precision is not None:
                vla_cfg = replace(vla_cfg, precision=args.precision)

            vla = SmolVLALeader(
                obs_provider=_get_tick_obs,
                instruction=episode.instruction,
                cfg=vla_cfg,
                on_phase=_on_phase,
            )
            print(f"SmolVLA: {vla.runtime_info}", flush=True)
            if args.leader == "deepseek_smolvla":
                from robot_agent.leaders.deepseek import DeepSeekPlanner, DeepSeekSmolVLALeader

                planner = DeepSeekPlanner(model=args.deepseek_model)
                print(
                    f"DeepSeek: {planner.model} (replan every {args.replan_interval:.1f}s)",
                    flush=True,
                )
                leader = DeepSeekSmolVLALeader(
                    planner=planner,
                    vla=vla,
                    obs_provider=_get_tick_obs,
                    task_instruction=episode.instruction,
                    replan_interval_s=args.replan_interval,
                    on_phase=_on_phase,
                )
            else:
                leader = vla
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        follower.close()
        return 1

    scorer: packing.PackingScorer | tidy.TidyScorer
    if episode.task == "order_packing":
        hold_s = packing.load_packing_config().hold_s
        scorer = packing.PackingScorer(episode, catalog=catalog, hold_s=hold_s)
    else:
        hold_s = tidy.load_tidy_config().hold_s
        scorer = tidy.TidyScorer(episode, catalog=catalog, hold_s=hold_s)

    if need_rerun:
        from robot_agent.viz.rerun_view import RerunStream

        rerun_stream = RerunStream(
            app_id=f"robot_agent_{episode.task}",
            serve_web=bool(args.rerun),
            web_port=int(args.rerun_port),
            save_path=args.save,
        )
        if rerun_stream.web_url:
            print(f"Rerun web viewer: {rerun_stream.web_url}", flush=True)
        if args.save is not None:
            print(f"Recording to: {args.save}", flush=True)

    dt = 1.0 / scene_cfg.control.rate_hz
    limit_s = min(float(episode.time_limit_s), float(args.max_seconds))
    max_ticks = int(limit_s / dt) + 1
    next_print_s = 0.0
    result = scorer.score(state, 0.0)

    try:
        start_wall = time.perf_counter()
        for tick in range(max_ticks):
            tick_obs_cache.clear()
            sim_t = tick * dt
            action = scene_cfg.home_pose if leader is None else leader.get_action(sim_t)
            follower.send_action(action)
            follower.step()

            if disturbance is not None and disturbance.maybe_apply(follower, state, sim_t):
                print(f"[t={sim_t:5.1f}s] Disturbance '{args.disturbance}' triggered!", flush=True)

            result = scorer.score(state, sim_t)
            score_line = _format_score(episode, result)
            if sim_t >= next_print_s:
                print(score_line, flush=True)
                next_print_s += 1.0

            if rerun_stream is not None:
                obs = _get_tick_obs()
                rerun_stream.log_step(
                    t=sim_t,
                    obs=obs,
                    action=action,
                    score_text=score_line,
                    phase_text=last_phase,
                    instruction=episode.instruction,
                )
                if args.rerun:
                    remaining = ((tick + 1) * dt) - (time.perf_counter() - start_wall)
                    if remaining > 0.0:
                        time.sleep(remaining)

            if result.done or sim_t >= limit_s:
                break

        print(f"Final: {_format_score(episode, result)}", flush=True)
    finally:
        if rerun_stream is not None:
            rerun_stream.close()
        follower.close()

    return 0 if result.success else 1


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``run-task``."""
    raise SystemExit(run_episode_cli(argv))


if __name__ == "__main__":
    main()
