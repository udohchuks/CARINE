"""Simulated SO-101 follower arm with a LeRobot-shaped interface."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from robot_agent.sim.config import SceneConfig
from robot_agent.sim.objects import Catalog, PlacedItem
from robot_agent.sim.render import Renderer, make_renderer
from robot_agent.sim.scene import build_model
from robot_agent.sim.units import JOINT_NAMES, to_lerobot, to_sim


class SimFollower:
    """MuJoCo-backed SO-101 follower matching LeRobot's action/observation shape.

    Exposes ``model`` and ``data`` for tools, but never includes object poses
    in observations.
    """

    def __init__(
        self,
        cfg: SceneConfig,
        items: list[PlacedItem] | None = None,
        catalog: Catalog | None = None,
        renderer_override: Renderer | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = build_model(cfg, items=items, catalog=catalog)
        self.data = mujoco.MjData(self.model)
        self._renderer: Renderer | None = renderer_override
        self._owns_renderer = renderer_override is None

        self._qpos_adr = np.array(
            [self.model.jnt_qposadr[self.model.joint(name).id] for name in JOINT_NAMES],
            dtype=np.intp,
        )
        self._act_ids = np.array(
            [self.model.actuator(name).id for name in JOINT_NAMES],
            dtype=np.intp,
        )
        self._ctrl_low = self.model.actuator_ctrlrange[self._act_ids, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[self._act_ids, 1].copy()
        gripper_index = JOINT_NAMES.index("gripper")
        self._gripper_range = (
            float(self._ctrl_low[gripper_index]),
            float(self._ctrl_high[gripper_index]),
        )

        self.reset()

    @property
    def action_features(self) -> dict[str, type]:
        """LeRobot-style action feature schema."""
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        """LeRobot-style observation feature schema (joints + camera shapes)."""
        features: dict[str, type | tuple[int, int, int]] = {
            f"{name}.pos": float for name in JOINT_NAMES
        }
        for cam_name, cam_cfg in self.cfg.cameras.items():
            width, height = cam_cfg.size
            features[cam_name] = (height, width, 3)
        return features

    @property
    def gripper_range(self) -> tuple[float, float]:
        """The gripper actuator's (min, max) in radians, read from the model."""
        return self._gripper_range

    def reset(self, q: dict[str, float] | None = None) -> None:
        """Reset to the config's home pose (or the given LeRobot pose) and run mj_forward."""
        mujoco.mj_resetData(self.model, self.data)
        pose = self.cfg.home_pose if q is None else q
        q_rad = np.clip(to_sim(pose, self._gripper_range), self._ctrl_low, self._ctrl_high)

        self.data.qpos[self._qpos_adr] = q_rad
        self.data.ctrl[self._act_ids] = q_rad
        mujoco.mj_forward(self.model, self.data)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """Convert action to radians, clip to actuator ranges, and return the clipped action."""
        target = to_sim(action, self._gripper_range)
        clipped = np.clip(target, self._ctrl_low, self._ctrl_high)
        self.data.ctrl[self._act_ids] = clipped
        return to_lerobot(clipped, self._gripper_range)

    def step(self) -> None:
        """Advance physics by one control tick (``cfg.physics.substeps`` substeps)."""
        mujoco.mj_step(self.model, self.data, nstep=self.cfg.physics.substeps)

    def get_observation(self) -> dict[str, Any]:
        """Return the six joint positions (LeRobot units) plus rendered camera images."""
        obs: dict[str, Any] = to_lerobot(self.data.qpos[self._qpos_adr], self._gripper_range)
        if self._renderer is None:
            self._renderer = make_renderer(self.cfg, self.model)
        for cam_name in self.cfg.cameras:
            obs[cam_name] = self._renderer.render(self.data, cam_name)
        return obs

    def joint_observation(self) -> dict[str, float]:
        """The six joint positions (LeRobot units) without rendering any camera."""
        return to_lerobot(self.data.qpos[self._qpos_adr], self._gripper_range)

    def gripper_signals(self) -> dict[str, float]:
        """Gripper servo signals, as on the real SO-101 (no simulator object state).

        ``cmd`` and ``actual`` are the commanded and measured jaw positions in LeRobot
        units (0-100); ``force`` is the actuator force, the sim stand-in for the servo's
        load reading. An object held between the jaws stops ``actual`` short of ``cmd``
        and keeps ``force`` high; an empty grasp lets ``actual`` reach ``cmd``.
        """
        g = JOINT_NAMES.index("gripper")
        cmd = to_lerobot(self.data.ctrl[self._act_ids], self._gripper_range)["gripper.pos"]
        actual = to_lerobot(self.data.qpos[self._qpos_adr], self._gripper_range)["gripper.pos"]
        force = float(self.data.actuator_force[self._act_ids[g]])
        return {"cmd": float(cmd), "actual": float(actual), "force": force}

    def close(self) -> None:
        """Close the renderer if this follower created it."""
        if self._owns_renderer and self._renderer is not None and hasattr(self._renderer, "close"):
            self._renderer.close()
            self._renderer = None
