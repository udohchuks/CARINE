"""Memory-optimized SmolVLA (System 1) leader implementing the Leader protocol."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot_agent.sim.config import resolve_path
from robot_agent.sim.units import JOINT_NAMES

DEFAULT_SMOLVLA_CONFIG = Path("configs/vla/smolvla.yaml")


@dataclass(frozen=True)
class SmolVLAConfig:
    """Inference settings for ``SmolVLALeader``."""

    model_id: str = "lerobot/smolvla_base"
    device: str = "auto"
    precision: str = "auto"
    camera_order: tuple[str, ...] = ("scene", "wrist")
    max_joint_step_deg: float = 12.0
    compile_model: bool = False


def load_smolvla_config(path: str | Path | None = None) -> SmolVLAConfig:
    """Load ``SmolVLAConfig`` from YAML."""
    cfg_path = resolve_path(DEFAULT_SMOLVLA_CONFIG if path is None else path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("SmolVLA config root must be a mapping")
    cam_order = raw.get("camera_order", ["scene", "wrist"])
    return SmolVLAConfig(
        model_id=str(raw.get("model_id", "lerobot/smolvla_base")),
        device=str(raw.get("device", "auto")),
        precision=str(raw.get("precision", "auto")),
        camera_order=tuple(str(c) for c in cam_order),
        max_joint_step_deg=float(raw.get("max_joint_step_deg", 12.0)),
        compile_model=bool(raw.get("compile_model", False)),
    )


def smolvla_available() -> bool:
    """Return True if ``torch`` and ``lerobot`` are installed."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("lerobot") is not None
    )


def resolve_device_and_dtype(device_pref: str, precision_pref: str) -> tuple[str, str]:
    """Choose the best runtime device and autocast precision label (bf16/fp16/fp32)."""
    import torch

    if device_pref == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_pref

    if precision_pref != "auto":
        return device, precision_pref

    if device.startswith("cuda") and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return device, "bf16"
        return device, "fp16"
    return device, "fp32"


def map_cameras_to_policy_keys(
    obs: dict[str, Any],
    policy_image_keys: list[str],
    camera_order: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Map simulator camera names (scene, wrist) to whatever image keys the checkpoint expects."""
    available_cams = [
        name
        for name in camera_order
        if isinstance(obs.get(name), np.ndarray) and obs[name].ndim == 3
    ]
    if not available_cams:
        raise ValueError("Observation contains no RGB camera arrays")

    mapped: dict[str, np.ndarray] = {}
    for idx, pkey in enumerate(policy_image_keys):
        suffix = pkey.split(".")[-1]
        if suffix in obs and isinstance(obs[suffix], np.ndarray):
            mapped[pkey] = obs[suffix]
        elif idx < len(available_cams):
            mapped[pkey] = obs[available_cams[idx]]
        else:
            # Extra camera slot in base checkpoint (e.g. camera3): fill with black zeros matching shape.
            ref = obs[available_cams[0]]
            mapped[pkey] = np.zeros_like(ref)
    return mapped


def _clamp_action(
    raw_vec: np.ndarray,
    prev_action: dict[str, float] | None,
    max_step: float,
) -> dict[str, float]:
    """Convert a 6-element vector into a clamped LeRobot action dict."""
    if raw_vec.size < len(JOINT_NAMES):
        raise ValueError(f"Expected at least {len(JOINT_NAMES)} action values, got {raw_vec.size}")

    out: dict[str, float] = {}
    for idx, joint in enumerate(JOINT_NAMES):
        key = f"{joint}.pos"
        val = float(raw_vec[idx])
        if prev_action is not None and max_step > 0.0:
            prev = float(prev_action[key])
            val = prev + float(np.clip(val - prev, -max_step, max_step))
        lo, hi = (0.0, 100.0) if joint == "gripper" else (-100.0, 100.0)
        out[key] = float(np.clip(val, lo, hi))
    return out


class SmolVLALeader:
    """Runs a pretrained or fine-tuned LeRobot SmolVLA policy from observations only.

    Memory/compute optimizations:
    - Uses ``torch.inference_mode()`` and automatic bf16/fp16 autocast on CUDA.
    - Reuses SmolVLA's internal action chunk queue so VLM+diffusion runs once per chunk.
    - Clamps per-tick joint deltas to protect the arm during zero-shot evaluation.
    """

    def __init__(
        self,
        obs_provider: Callable[[], dict[str, Any]],
        instruction: str,
        *,
        cfg: SmolVLAConfig | None = None,
        policy_override: Any = None,
        preprocess_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        postprocess_override: Callable[[Any], Any] | None = None,
        image_keys_override: list[str] | None = None,
        on_phase: Callable[[float, str, str], None] | None = None,
    ) -> None:
        self._obs_provider = obs_provider
        self._instruction = instruction
        self.cfg = load_smolvla_config() if cfg is None else cfg
        self._on_phase = on_phase
        self._prev_action: dict[str, float] | None = None
        self._last_t: float = 0.0
        self._announced = False

        if policy_override is not None:
            self._policy = policy_override
            self._preprocess = preprocess_override or (lambda batch: batch)
            self._postprocess = postprocess_override or (lambda act: act)
            self._image_keys = (
                list(image_keys_override)
                if image_keys_override is not None
                else ["observation.images.camera1", "observation.images.camera2"]
            )
            self._device = "cpu"
            self._precision = "fp32"
            self._use_torch = False
            return

        if not smolvla_available():
            raise RuntimeError(
                "SmolVLA requires the 'vla' extra (torch + lerobot[smolvla]). Install on RunPod with:\n"
                "  uv sync --extra sim --extra dev --extra viz --extra vla"
            )

        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self._device, self._precision = resolve_device_and_dtype(
            self.cfg.device, self.cfg.precision
        )
        self._use_torch = True

        policy = SmolVLAPolicy.from_pretrained(self.cfg.model_id)
        policy = policy.to(self._device).eval()
        if self.cfg.compile_model and self._device.startswith("cuda"):
            policy = torch.compile(policy)
        self._policy = policy

        self._preprocess, self._postprocess = make_pre_post_processors(
            policy.config,
            self.cfg.model_id,
            preprocessor_overrides={"device_processor": {"device": self._device}},
        )
        self._image_keys = list(policy.config.image_features.keys())

    @property
    def instruction(self) -> str:
        """Current language instruction passed to SmolVLA."""
        return self._instruction

    @property
    def runtime_info(self) -> str:
        """Human-readable summary of model, device, and precision."""
        return f"{self.cfg.model_id} (device={self._device}, precision={self._precision})"

    def set_instruction(self, text: str, t: float | None = None) -> None:
        """Update the subtask instruction and clear any stale queued action chunk."""
        cleaned = text.strip()
        if cleaned and cleaned != self._instruction:
            self._instruction = cleaned
            if hasattr(self._policy, "reset"):
                self._policy.reset()
            if self._on_phase is not None:
                self._on_phase(self._last_t if t is None else t, "smolvla", cleaned)

    def reset(self) -> None:
        """Reset SmolVLA's internal action chunk queue and smoothing state."""
        self._prev_action = None
        self._announced = False
        if hasattr(self._policy, "reset"):
            self._policy.reset()

    def _build_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        state_vec = np.array(
            [float(obs[f"{j}.pos"]) for j in JOINT_NAMES],
            dtype=np.float32,
        )
        cam_map = map_cameras_to_policy_keys(obs, self._image_keys, self.cfg.camera_order)

        if not self._use_torch:
            batch: dict[str, Any] = {
                "observation.state": state_vec[None, :],
                "task": self._instruction,
            }
            for k, img in cam_map.items():
                batch[k] = img
            return batch

        import torch

        batch = {
            "observation.state": torch.from_numpy(state_vec).unsqueeze(0).to(self._device),
            "task": self._instruction,
        }
        for k, img in cam_map.items():
            # Convert HxWx3 uint8 -> 1x3xHxW float32 in [0, 1].
            tensor = (
                torch.from_numpy(np.ascontiguousarray(img))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self._device, dtype=torch.float32)
                .div_(255.0)
            )
            batch[k] = tensor
        return batch

    def get_action(self, t: float) -> dict[str, float]:
        """Query SmolVLA from the latest observation and return a clamped LeRobot action."""
        self._last_t = t
        if not self._announced and self._on_phase is not None:
            self._on_phase(t, "smolvla", self._instruction)
            self._announced = True

        obs = self._obs_provider()
        if self._prev_action is None:
            self._prev_action = {f"{j}.pos": float(obs[f"{j}.pos"]) for j in JOINT_NAMES}

        batch = self._build_batch(obs)
        batch = self._preprocess(batch)

        if not self._use_torch:
            raw_action = self._postprocess(self._policy.select_action(batch))
            vec = np.asarray(raw_action, dtype=np.float64).reshape(-1)
        else:
            import torch

            amp_dtype = (
                torch.bfloat16
                if self._precision == "bf16"
                else (torch.float16 if self._precision == "fp16" else None)
            )
            use_amp = amp_dtype is not None and self._device.startswith("cuda")
            with torch.inference_mode():
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        raw_action = self._policy.select_action(batch)
                else:
                    raw_action = self._policy.select_action(batch)
                raw_action = self._postprocess(raw_action)
            vec = raw_action.detach().float().cpu().numpy().reshape(-1)

        action = _clamp_action(vec, self._prev_action, self.cfg.max_joint_step_deg)
        self._prev_action = action
        return dict(action)
