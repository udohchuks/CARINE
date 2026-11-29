"""Collect clean teacher demonstrations in LeRobot dataset format for SmolVLA fine-tuning.

Records strictly real-SO-101 runtime signals (``scene`` and ``wrist`` RGB cameras,
6 joint positions, 6 joint commands, and task instruction) — never privileged
object poses. Keeps only successful teacher episodes and writes a JSON manifest
plus a sample 30 FPS verification video of the first episode.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from robot_agent.sim.units import JOINT_NAMES
from robot_agent.tools.check_render import configure_gl


def _lerobot_dataset_available() -> bool:
    return importlib.util.find_spec("lerobot.datasets.lerobot_dataset") is not None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect successful PrivilegedTeacher demonstrations for SmolVLA fine-tuning."
    )
    parser.add_argument(
        "--task",
        choices=("order_packing", "sort_and_tidy"),
        default="order_packing",
        help="Task to collect demonstrations for (default: order_packing).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of successful episodes to collect (default: 50).",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="First episode seed to try (default: 0).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum seeds to try before stopping (default: max(episodes * 2, episodes + 10)).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for the dataset, manifest, and sample verification video.",
    )
    parser.add_argument(
        "--repo-id",
        default="local/so101_order_packing",
        help="LeRobot dataset repo_id metadata label (default: local/so101_order_packing).",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "lerobot", "npz"),
        default="auto",
        help="Dataset format: 'lerobot' (v3 parquet+mp4), 'npz' (lightweight local), or 'auto'.",
    )
    parser.add_argument("--config", default=None, help="Optional scene YAML config.")
    parser.add_argument("--catalog", default=None, help="Optional object catalog YAML.")
    parser.add_argument(
        "--background",
        choices=("generic_grey", "lab_room", "studio"),
        default=None,
        help="Optional scene background override.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=90.0,
        help="Hard cap on simulated episode duration in seconds (default: 90).",
    )
    parser.add_argument(
        "--gl",
        choices=("auto", "egl", "osmesa", "glfw"),
        default="auto",
        help="MuJoCo OpenGL backend (default: auto).",
    )
    return parser


def _lerobot_features(width: int, height: int) -> dict[str, dict[str, Any]]:
    joint_names = list(JOINT_NAMES)
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": joint_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": joint_names,
        },
        "observation.images.scene": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
    }


def _record_episode(
    *,
    scene_cfg: Any,
    episode: Any,
    catalog: Any,
    max_seconds: float,
) -> tuple[bool, list[dict[str, Any]], float]:
    """Run PrivilegedTeacher on one episode and buffer clean frames if successful."""
    from robot_agent.leaders.teacher import PrivilegedTeacher, load_teacher_config, make_tool_ik
    from robot_agent.sim.follower import SimFollower
    from robot_agent.sim.state import PrivilegedState
    from robot_agent.tasks import packing, tidy

    follower = SimFollower(scene_cfg, items=episode.items, catalog=catalog)
    state = PrivilegedState(follower.model, follower.data)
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
    )

    if episode.task == "order_packing":
        hold_s = packing.load_packing_config().hold_s
        scorer: Any = packing.PackingScorer(episode, catalog=catalog, hold_s=hold_s)
    else:
        hold_s = tidy.load_tidy_config().hold_s
        scorer = tidy.TidyScorer(episode, catalog=catalog, hold_s=hold_s)

    dt = 1.0 / scene_cfg.control.rate_hz
    limit_s = min(float(episode.time_limit_s), float(max_seconds))
    max_ticks = int(limit_s / dt) + 1
    frames: list[dict[str, Any]] = []
    result = scorer.score(state, 0.0)
    final_t = 0.0

    try:
        for tick in range(max_ticks):
            sim_t = tick * dt
            final_t = sim_t
            obs = follower.get_observation()
            action = leader.get_action(sim_t)
            clipped = follower.send_action(action)
            follower.step()

            state_vec = np.array([float(obs[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float32)
            action_vec = np.array([float(clipped[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float32)
            frames.append(
                {
                    "observation.state": state_vec,
                    "action": action_vec,
                    "observation.images.scene": obs["scene"],
                    "observation.images.wrist": obs["wrist"],
                    "task": episode.instruction,
                }
            )

            result = scorer.score(state, sim_t)
            if result.done or sim_t >= limit_s:
                break
    finally:
        follower.close()

    return bool(result.success), frames, final_t


def collect_demos_cli(argv: list[str] | None = None) -> int:
    """CLI implementation for ``collect-demos``."""
    args = _build_parser().parse_args(argv)
    fmt = args.format
    if fmt == "auto":
        fmt = "lerobot" if _lerobot_dataset_available() else "npz"
    if fmt == "lerobot" and not _lerobot_dataset_available():
        print(
            "LeRobot dataset writer requires the 'vla' extra (lerobot[dataset]). "
            "Use --format npz locally or install --extra vla on RunPod.",
            file=sys.stderr,
        )
        return 1

    configure_gl(args.gl)

    from robot_agent.sim.config import load_scene_config, repo_root
    from robot_agent.sim.objects import load_catalog
    from robot_agent.tools.view_task import _load_episode
    from robot_agent.viz.figures import FigureArchive, _git_info
    from robot_agent.viz.video import VideoRecorder, compose_side_by_side

    scene_cfg = load_scene_config(args.config)
    if args.background is not None:
        scene_cfg = replace(scene_cfg, background=replace(scene_cfg.background, kind=args.background))
    catalog = load_catalog(args.catalog)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = int(scene_cfg.control.rate_hz)
    width, height = scene_cfg.cameras["scene"].size

    lerobot_ds: Any = None
    if fmt == "lerobot":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds_root = out_dir / "dataset"
        lerobot_ds = LeRobotDataset.create(
            repo_id=args.repo_id,
            root=ds_root,
            fps=fps,
            robot_type="so101_follower",
            features=_lerobot_features(width, height),
            use_videos=True,
        )

    max_attempts = (
        int(args.max_attempts)
        if args.max_attempts is not None
        else max(args.episodes * 3, args.episodes + 20)
    )
    saved_episodes: list[dict[str, Any]] = []
    skipped_seeds: list[int] = []
    total_frames = 0

    for attempt in range(max_attempts):
        if len(saved_episodes) >= args.episodes:
            break
        seed = args.seed_start + attempt
        ep_ns = argparse.Namespace(task=args.task, seed=seed, episode_file=None, index=0)
        episode = _load_episode(ep_ns, catalog)
        ok, frames, duration_s = _record_episode(
            scene_cfg=scene_cfg,
            episode=episode,
            catalog=catalog,
            max_seconds=args.max_seconds,
        )
        if not ok:
            skipped_seeds.append(seed)
            print(f"[skip] seed={seed} failed after {duration_s:.1f}s", flush=True)
            continue

        ep_idx = len(saved_episodes)
        if fmt == "lerobot":
            for frame in frames:
                lerobot_ds.add_frame(frame)
            lerobot_ds.save_episode()
        else:
            ep_dir = out_dir / "episodes"
            ep_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                ep_dir / f"ep_{ep_idx:04d}_seed{seed}.npz",
                state=np.stack([f["observation.state"] for f in frames], axis=0),
                action=np.stack([f["action"] for f in frames], axis=0),
                scene=np.stack([f["observation.images.scene"] for f in frames], axis=0),
                wrist=np.stack([f["observation.images.wrist"] for f in frames], axis=0),
                instruction=episode.instruction,
                seed=seed,
            )

        # Save a 30 FPS verification video + labeled start/mid/end frames for episode 0.
        if ep_idx == 0 and frames:
            vid = VideoRecorder(out_dir / "sample_ep000.mp4", fps=fps)
            for frame in frames:
                vid.write(
                    compose_side_by_side(
                        frame["observation.images.scene"],
                        frame["observation.images.wrist"],
                    )
                )
            vid.close()

            arch = FigureArchive(
                out_dir / "sample_figures",
                run_id=f"{args.task}_teacher_demo_seed{seed}",
                common_meta={
                    "task": args.task,
                    "seed": seed,
                    "instruction": episode.instruction,
                    "leader": "teacher",
                    "dataset_repo_id": args.repo_id,
                    "dataset_format": fmt,
                },
                repo_dir=repo_root(),
            )
            for tag, idx in [("start", 0), ("mid", len(frames) // 2), ("end", len(frames) - 1)]:
                arch.save_figure(
                    scene_raw=frames[idx]["observation.images.scene"],
                    wrist_raw=frames[idx]["observation.images.wrist"],
                    tag=tag,
                    sim_time_s=idx / fps,
                    tick=idx,
                    caption=f"Teacher demo ep 0 ({tag}) — {episode.instruction}",
                )

        total_frames += len(frames)
        saved_episodes.append(
            {
                "episode_index": ep_idx,
                "seed": seed,
                "frames": len(frames),
                "duration_s": round(duration_s, 2),
                "instruction": episode.instruction,
            }
        )
        print(
            f"[saved {ep_idx + 1}/{args.episodes}] seed={seed} frames={len(frames)} "
            f"({duration_s:.1f}s) — {episode.instruction}",
            flush=True,
        )

    if lerobot_ds is not None and hasattr(lerobot_ds, "finalize"):
        lerobot_ds.finalize()

    git_commit, git_dirty = _git_info(repo_root())
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "task": args.task,
        "repo_id": args.repo_id,
        "format": fmt,
        "fps": fps,
        "resolution": [width, height],
        "background": scene_cfg.background.kind,
        "requested_episodes": args.episodes,
        "collected_episodes": len(saved_episodes),
        "skipped_seeds": skipped_seeds,
        "total_frames": total_frames,
        "episodes": saved_episodes,
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Collected {len(saved_episodes)}/{args.episodes} episodes "
        f"({total_frames} frames, format={fmt}) in {out_dir}",
        flush=True,
    )
    return 0 if len(saved_episodes) == args.episodes else 1


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``collect-demos``."""
    raise SystemExit(collect_demos_cli(argv))


if __name__ == "__main__":
    main()
