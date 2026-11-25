"""Unit conversions between LeRobot conventions and MuJoCo radians.

This is the only module where joint units change:
- Arm joints: degrees (LeRobot) <-> radians (MuJoCo).
- Gripper: 0..100 (LeRobot) <-> the gripper actuator's range in radians (MuJoCo).

The gripper range is passed in by the caller, read from the model, so the model
stays the single source of truth.

Assumption: simulation zero equals the real arm's calibrated zero.
Calibration (step 0a.4) will check this assumption.
"""

from __future__ import annotations

import numpy as np

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def to_sim(action: dict[str, float], gripper_range: tuple[float, float]) -> np.ndarray:
    """Convert a LeRobot action dict (degrees, gripper 0-100) to MuJoCo radians.

    ``gripper_range`` is the gripper actuator's (min, max) in radians.
    Values are not clipped here; actuator clipping happens when sending commands.
    """
    g_min, g_max = gripper_range
    q = np.empty(len(JOINT_NAMES), dtype=np.float64)
    for i, name in enumerate(JOINT_NAMES):
        value = float(action[f"{name}.pos"])
        if name == "gripper":
            q[i] = g_min + (value / 100.0) * (g_max - g_min)
        else:
            q[i] = np.deg2rad(value)
    return q


def to_lerobot(q: np.ndarray, gripper_range: tuple[float, float]) -> dict[str, float]:
    """Convert a MuJoCo joint vector in radians to a LeRobot dict (degrees, gripper 0-100).

    ``gripper_range`` is the gripper actuator's (min, max) in radians.
    Values are not clipped here.
    """
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (len(JOINT_NAMES),):
        raise ValueError(f"expected shape ({len(JOINT_NAMES)},), got {arr.shape}")

    g_min, g_max = gripper_range
    out: dict[str, float] = {}
    for i, name in enumerate(JOINT_NAMES):
        if name == "gripper":
            out[f"{name}.pos"] = float((arr[i] - g_min) / (g_max - g_min) * 100.0)
        else:
            out[f"{name}.pos"] = float(np.rad2deg(arr[i]))
    return out
