"""Project predicted SO-101 action chunks onto a calibrated camera image.

Real-robot rule: this module uses ONLY robot forward kinematics (``so101.xml``)
and calibrated camera intrinsics/extrinsics, with optional calibration noise.
It never reads object poses or mutates the live simulation state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from robot_agent.sim.units import JOINT_NAMES, to_sim


@dataclass(frozen=True)
class CalibrationNoise:
    """Simulated hand-eye camera calibration error (Rule 4)."""

    pos_std_m: float = 0.0
    rot_std_deg: float = 0.0
    fovy_std_deg: float = 0.0

    def is_zero(self) -> bool:
        """Return True when all calibration error terms are zero."""
        return self.pos_std_m == 0.0 and self.rot_std_deg == 0.0 and self.fovy_std_deg == 0.0

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable dictionary of calibration noise settings."""
        return asdict(self)


@dataclass(frozen=True)
class ProjectedChunk:
    """Result of projecting an ``(H, 6)`` LeRobot action chunk into 2D camera space."""

    points_3d: np.ndarray  # (H, 3) world coordinates in metres
    pixels: np.ndarray  # (H, 2) floating-point (u, v) pixel coordinates
    depths: np.ndarray  # (H,) depth along camera optical axis (m)
    in_bounds: np.ndarray  # (H,) bool mask of points visible in frame
    gripper: np.ndarray  # (H,) gripper command in 0..100
    current_pixel: tuple[float, float] | None
    camera: str
    image_size: tuple[int, int]  # (width, height)
    calibration_noise: CalibrationNoise

    def summary_dict(self) -> dict[str, Any]:
        """Compact JSON-serializable summary for figure metadata."""
        valid_idx = np.flatnonzero(self.in_bounds)
        # Sample up to 10 evenly spaced waypoints for compact metadata.
        sample_idx = (
            np.linspace(0, len(self.pixels) - 1, min(10, len(self.pixels)), dtype=int)
            if len(self.pixels) > 0
            else np.array([], dtype=int)
        )
        return {
            "camera": self.camera,
            "horizon": len(self.pixels),
            "visible_steps": len(valid_idx),
            "current_pixel": (
                [round(float(self.current_pixel[0]), 1), round(float(self.current_pixel[1]), 1)]
                if self.current_pixel is not None
                else None
            ),
            "sample_pixels_uv": [
                [round(float(self.pixels[i, 0]), 1), round(float(self.pixels[i, 1]), 1)]
                for i in sample_idx
            ],
            "gripper_min": round(float(np.min(self.gripper)), 1) if len(self.gripper) else None,
            "gripper_max": round(float(np.max(self.gripper)), 1) if len(self.gripper) else None,
            "calibration_noise": self.calibration_noise.to_dict(),
        }


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix from unit axis and angle in radians."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis / norm
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(angle_rad) * skew
        + (1.0 - np.cos(angle_rad)) * (skew @ skew)
    )


class ActionChunkProjector:
    """Forward-kinematics + calibrated-camera projector for SO-101 action chunks.

    Uses a private scratch ``MjData`` so ``mj_kinematics`` never touches the live
    simulator state.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        gripper_range: tuple[float, float],
        *,
        camera: str = "scene",
        site_name: str = "gripperframe",
        image_size: tuple[int, int] = (640, 480),
        calibration_noise: CalibrationNoise | None = None,
        rng_seed: int = 0,
    ) -> None:
        self._model = model
        self._scratch = mujoco.MjData(model)
        self._gripper_range = (float(gripper_range[0]), float(gripper_range[1]))
        self._camera = camera
        self._image_size = (int(image_size[0]), int(image_size[1]))
        self._calib_noise = calibration_noise or CalibrationNoise()

        self._qpos_adr = np.array(
            [model.jnt_qposadr[model.joint(name).id] for name in JOINT_NAMES],
            dtype=np.intp,
        )
        self._ctrl_low = np.array(
            [model.actuator_ctrlrange[model.actuator(name).id, 0] for name in JOINT_NAMES],
            dtype=np.float64,
        )
        self._ctrl_high = np.array(
            [model.actuator_ctrlrange[model.actuator(name).id, 1] for name in JOINT_NAMES],
            dtype=np.float64,
        )

        self._cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if self._cam_id < 0:
            raise KeyError(f"Camera {camera!r} not found in MuJoCo model")

        self._site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self._site_id < 0:
            raise KeyError(f"Site {site_name!r} not found in MuJoCo model")

        # Run mj_forward once on scratch data so cam_xpos and cam_xmat are populated
        # (mj_kinematics alone does not run mj_camlight).
        mujoco.mj_forward(self._model, self._scratch)
        cam_pos = self._scratch.cam_xpos[self._cam_id].copy()
        cam_mat = self._scratch.cam_xmat[self._cam_id].reshape(3, 3).copy()
        cam_fovy = float(self._model.cam_fovy[self._cam_id])

        if not self._calib_noise.is_zero():
            rng = np.random.default_rng(rng_seed)
            if self._calib_noise.pos_std_m > 0.0:
                cam_pos = cam_pos + rng.normal(0.0, self._calib_noise.pos_std_m, size=3)
            if self._calib_noise.rot_std_deg > 0.0:
                axis = rng.normal(size=3)
                angle_rad = float(np.deg2rad(rng.normal(0.0, self._calib_noise.rot_std_deg)))
                cam_mat = _rodrigues(axis, angle_rad) @ cam_mat
            if self._calib_noise.fovy_std_deg > 0.0:
                cam_fovy = float(
                    np.clip(
                        cam_fovy + rng.normal(0.0, self._calib_noise.fovy_std_deg),
                        10.0,
                        150.0,
                    )
                )

        self._cam_pos = cam_pos
        self._cam_mat = cam_mat
        self._cam_fovy = cam_fovy

    @property
    def calibration_noise(self) -> CalibrationNoise:
        """Return the calibration noise configuration used by this projector."""
        return self._calib_noise

    def fk_gripper_pos(self, joint_lerobot: np.ndarray) -> np.ndarray:
        """Compute 3D world position of ``gripperframe`` for one LeRobot joint vector."""
        action_dict = {f"{name}.pos": float(joint_lerobot[i]) for i, name in enumerate(JOINT_NAMES)}
        q_rad = np.clip(
            to_sim(action_dict, self._gripper_range),
            self._ctrl_low,
            self._ctrl_high,
        )
        self._scratch.qpos[self._qpos_adr] = q_rad
        mujoco.mj_kinematics(self._model, self._scratch)
        return self._scratch.site_xpos[self._site_id].copy()

    def project_world_points(
        self,
        points_3d: np.ndarray,
        image_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ``(N, 3)`` world points into ``(pixels, depths, in_bounds)``."""
        width, height = self._image_size if image_size is None else image_size
        pts = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)

        # MuJoCo camera frame: +X right, +Y up, -Z forward.
        p_cam = (pts - self._cam_pos[None, :]) @ self._cam_mat
        depths = -p_cam[:, 2]
        safe_z = np.where(depths > 1e-4, depths, 1e-4)

        fy = (height / 2.0) / np.tan(np.deg2rad(self._cam_fovy) / 2.0)
        fx = fy
        cx = width / 2.0
        cy = height / 2.0

        u = cx + fx * (p_cam[:, 0] / safe_z)
        v = cy - fy * (p_cam[:, 1] / safe_z)
        pixels = np.stack([u, v], axis=-1)
        in_bounds = (depths > 1e-4) & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
        return pixels, depths, in_bounds

    def project_chunk(
        self,
        chunk: np.ndarray,
        *,
        current_obs: dict[str, Any] | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> ProjectedChunk:
        """Run FK on an ``(H, 6)`` LeRobot chunk and project all steps onto the camera."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] < len(JOINT_NAMES):
            raise ValueError(
                f"Expected chunk of shape (H, {len(JOINT_NAMES)}), got {arr.shape}"
            )

        size = self._image_size if image_size is None else (int(image_size[0]), int(image_size[1]))
        if arr.shape[0] == 0:
            points_3d = np.zeros((0, 3), dtype=np.float64)
        else:
            points_3d = np.stack(
                [self.fk_gripper_pos(arr[i]) for i in range(arr.shape[0])],
                axis=0,
            )
        pixels, depths, in_bounds = self.project_world_points(points_3d, image_size=size)
        gripper = arr[:, JOINT_NAMES.index("gripper")].copy()

        current_pixel: tuple[float, float] | None = None
        if current_obs is not None and all(f"{j}.pos" in current_obs for j in JOINT_NAMES):
            cur_vec = np.array([float(current_obs[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float64)
            cur_3d = self.fk_gripper_pos(cur_vec)[None, :]
            cur_px, _, cur_ok = self.project_world_points(cur_3d, image_size=size)
            if bool(cur_ok[0]):
                current_pixel = (float(cur_px[0, 0]), float(cur_px[0, 1]))

        return ProjectedChunk(
            points_3d=points_3d,
            pixels=pixels,
            depths=depths,
            in_bounds=in_bounds,
            gripper=gripper,
            current_pixel=current_pixel,
            camera=self._camera,
            image_size=size,
            calibration_noise=self._calib_noise,
        )


def _step_color(frac: float) -> tuple[int, int, int, int]:
    """Interpolate a high-contrast trajectory color from cyan -> amber -> magenta."""
    t = float(np.clip(frac, 0.0, 1.0))
    if t < 0.5:
        s = t * 2.0
        r = int(0 + s * (255 - 0))
        g = int(229 + s * (179 - 229))
        b = int(255 + s * (0 - 255))
    else:
        s = (t - 0.5) * 2.0
        r = int(255 + s * (255 - 255))
        g = int(179 + s * (42 - 179))
        b = int(0 + s * (133 - 0))
    return (r, g, b, 235)


def draw_projected_chunk(
    image: np.ndarray,
    projected: ProjectedChunk,
    *,
    executed_steps: int = 0,
    label: str | None = None,
    show_legend: bool = True,
    gripper_closed_threshold: float = 35.0,
) -> np.ndarray:
    """Render a ``ProjectedChunk`` onto a copy of an ``(H, W, 3)`` RGB image."""
    base = Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    horizon = len(projected.pixels)
    exec_n = int(np.clip(executed_steps, 0, horizon))

    # 1. Draw connecting segments (executed prefix in muted slate, future in time gradient).
    for i in range(horizon - 1):
        if not (projected.in_bounds[i] and projected.in_bounds[i + 1]):
            continue
        p0 = (float(projected.pixels[i, 0]), float(projected.pixels[i, 1]))
        p1 = (float(projected.pixels[i + 1, 0]), float(projected.pixels[i + 1, 1]))
        draw.line([p0, p1], fill=(15, 18, 24, 150), width=5)
        if i < exec_n:
            color = (180, 190, 205, 150)
            width = 2
        else:
            denom = max(1, horizon - 1 - exec_n)
            color = _step_color((i - exec_n) / denom)
            width = 3
        draw.line([p0, p1], fill=color, width=width)

    # 2. Draw step markers showing gripper state (filled = closed/grasping, hollow = open).
    stride = max(1, horizon // 12)
    marker_indices = sorted(set(range(0, horizon, stride)) | ({horizon - 1} if horizon > 0 else set()))
    for idx in marker_indices:
        if not projected.in_bounds[idx]:
            continue
        u, v = float(projected.pixels[idx, 0]), float(projected.pixels[idx, 1])
        closed = float(projected.gripper[idx]) < gripper_closed_threshold
        is_end = idx == horizon - 1
        r = 5.5 if is_end else 3.5
        if idx < exec_n:
            color = (190, 200, 215, 175)
        else:
            denom = max(1, horizon - 1 - exec_n)
            color = _step_color((idx - exec_n) / denom)
        bbox = [u - r, v - r, u + r, v + r]
        if closed:
            draw.ellipse(bbox, fill=color, outline=(15, 18, 24, 230), width=2)
        else:
            draw.ellipse(bbox, fill=(15, 18, 24, 120), outline=color, width=2)

    # 3. Draw current actual gripper tip as a crisp white ring.
    if projected.current_pixel is not None:
        cu, cv = projected.current_pixel
        r = 7.0
        draw.ellipse([cu - r, cv - r, cu + r, cv + r], outline=(15, 18, 24, 240), width=4)
        draw.ellipse([cu - r, cv - r, cu + r, cv + r], outline=(255, 255, 255, 255), width=2)

    # 4. Compact translucent legend badge (only on projected image, never on raw).
    if show_legend:
        lines: list[str] = []
        if label:
            lines.append(label)
        lines.append(f"Chunk H={horizon} (exec={exec_n})  |  o=open  *=close  O=now")
        pad = 8
        line_h = 14
        box_w = min(base.width - 16, max(240, max(len(ln) for ln in lines) * 6 + 2 * pad))
        box_h = len(lines) * line_h + 2 * pad + 10
        draw.rounded_rectangle([8, 8, 8 + box_w, 8 + box_h], radius=6, fill=(12, 16, 24, 185))
        y = 8 + pad
        for ln in lines:
            draw.text((8 + pad, y), ln, fill=(242, 246, 252, 245))
            y += line_h
        # Mini gradient bar at bottom of badge.
        bar_x0, bar_x1 = 8 + pad, 8 + box_w - pad
        bar_y = y + 3
        n_seg = 24
        for s in range(n_seg):
            x0 = bar_x0 + (bar_x1 - bar_x0) * (s / n_seg)
            x1 = bar_x0 + (bar_x1 - bar_x0) * ((s + 1) / n_seg)
            draw.line([(x0, bar_y), (x1, bar_y)], fill=_step_color(s / (n_seg - 1)), width=3)

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(combined, dtype=np.uint8)
