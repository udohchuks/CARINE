"""Raw teacher records: everything one teacher run produced, saved once.

Recording happens in two passes:

1. **Physics pass (no cameras).** The teacher runs on sim state only, so nothing is
   rendered. Every tick saves the full MuJoCo physics state plus the frame data below.
   Failed runs are dropped here, before any rendering cost.
2. **Render pass (kept runs only).** Each saved physics state is loaded back into the sim
   and both cameras are rendered. No physics runs again, so the images match the run
   exactly. The same run can be re-rendered later with other lighting or textures.

Layout of one run directory::

    frames.npz             per-frame arrays (see ``RawRunWriter.add``), incl. ``sim_state``
    meta.json              seed, task, objects, mode, outcome
    events.json            phase events [(tick, object, phase text), ...]
    scene.mp4, wrist.mp4   camera videos, written by the render pass
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robot_agent.viz.video import VideoRecorder

PHASES: tuple[str, ...] = (
    "idle",
    "approach_via",
    "approach",
    "descend",
    "close",
    "lift",
    "transfer_via",
    "transfer",
    "lower",
    "release",
    "retreat",
    "back_off",
    "home",
    "done",
)
PHASE_ID = {name: i for i, name in enumerate(PHASES)}
SIM_STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS

_COLUMNS = (
    "t",
    "sim_state",
    "state",
    "action_label",
    "action_executed",
    "phase_id",
    "obj_id",
    "retry",
    "gripper_cmd",
    "gripper_actual",
    "gripper_force",
    "item_pos",
    "item_quat",
    "in_box",
    "in_gripper",
    "train_mask",
)


class RawRunWriter:
    """Collects one teacher run frame by frame (physics pass), then writes or discards it."""

    def __init__(self, run_dir: str | Path, items: list[str]) -> None:
        self.run_dir = Path(run_dir)
        self.items = list(items)
        self._item_index = {name: i for i, name in enumerate(self.items)}
        self._cols: dict[str, list[Any]] = {key: [] for key in _COLUMNS}

    def add(
        self,
        *,
        t: float,
        sim_state: np.ndarray,
        state: np.ndarray,
        action_label: np.ndarray,
        action_executed: np.ndarray,
        phase: str,
        obj: str | None,
        retry: int,
        gripper: dict[str, float],
        item_pos: np.ndarray,
        item_quat: np.ndarray,
        in_box: np.ndarray,
        in_gripper: np.ndarray,
        train_mask: bool = True,
    ) -> None:
        """Append one frame. ``action_label`` is the teacher's clean intended action."""
        c = self._cols
        c["t"].append(float(t))
        c["sim_state"].append(np.asarray(sim_state, dtype=np.float64))
        c["state"].append(np.asarray(state, dtype=np.float32))
        c["action_label"].append(np.asarray(action_label, dtype=np.float32))
        c["action_executed"].append(np.asarray(action_executed, dtype=np.float32))
        c["phase_id"].append(PHASE_ID.get(phase, -1))
        c["obj_id"].append(self._item_index.get(obj, -1) if obj is not None else -1)
        c["retry"].append(int(retry))
        c["gripper_cmd"].append(float(gripper["cmd"]))
        c["gripper_actual"].append(float(gripper["actual"]))
        c["gripper_force"].append(float(gripper["force"]))
        c["item_pos"].append(np.asarray(item_pos, dtype=np.float32))
        c["item_quat"].append(np.asarray(item_quat, dtype=np.float32))
        c["in_box"].append(np.asarray(in_box, dtype=bool))
        c["in_gripper"].append(np.asarray(in_gripper, dtype=bool))
        c["train_mask"].append(bool(train_mask))

    @property
    def frame_count(self) -> int:
        return len(self._cols["t"])

    def close(self, meta: dict[str, Any], events: list[tuple[int, str, str]]) -> Path:
        """Write the arrays, metadata and phase events (no videos yet)."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        arrays = {
            k: np.stack(v) if isinstance(v[0], np.ndarray) else np.asarray(v) for k, v in self._cols.items()
        }
        np.savez_compressed(self.run_dir / "frames.npz", **arrays)
        full_meta = dict(meta)
        full_meta.update({"items": self.items, "phases": list(PHASES), "frames": self.frame_count})
        (self.run_dir / "meta.json").write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
        (self.run_dir / "events.json").write_text(
            json.dumps([list(e) for e in events], indent=1) + "\n", encoding="utf-8"
        )
        return self.run_dir


def render_run(run_dir: str | Path, follower: Any, cameras: list[str], fps: int) -> int:
    """Render pass: load each saved physics state and write one video per camera.

    ``follower`` must be a ``SimFollower`` built for the same episode (same items), with a
    real renderer. Returns the number of frames written.
    """
    d = Path(run_dir)
    with np.load(d / "frames.npz") as z:
        states = z["sim_state"]
    videos = {cam: VideoRecorder(d / f"{cam}.mp4", fps=fps) for cam in cameras}
    try:
        for s in states:
            mujoco.mj_setState(follower.model, follower.data, s, SIM_STATE_SPEC)
            mujoco.mj_forward(follower.model, follower.data)
            obs = follower.get_observation()
            for cam in cameras:
                videos[cam].write(obs[cam])
    finally:
        for vid in videos.values():
            vid.close()
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({"cameras": list(cameras), "fps": fps})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return len(states)


@dataclass(frozen=True)
class RawRun:
    """A loaded raw record."""

    run_dir: Path
    meta: dict[str, Any]
    events: list[tuple[int, str, str]]
    frames: dict[str, np.ndarray]

    @property
    def items(self) -> list[str]:
        return list(self.meta["items"])

    def phase_at(self, i: int) -> str:
        pid = int(self.frames["phase_id"][i])
        return PHASES[pid] if pid >= 0 else "unknown"

    def object_at(self, i: int) -> str | None:
        oid = int(self.frames["obj_id"][i])
        return self.items[oid] if oid >= 0 else None


def load_raw_run(run_dir: str | Path) -> RawRun:
    """Load a run directory written by ``RawRunWriter`` (and ``render_run``)."""
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    events = [tuple(e) for e in json.loads((d / "events.json").read_text(encoding="utf-8"))]
    with np.load(d / "frames.npz") as z:
        frames = {k: z[k] for k in z.files}
    return RawRun(run_dir=d, meta=meta, events=events, frames=frames)
