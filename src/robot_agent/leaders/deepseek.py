"""DeepSeek (System 2) multimodal API orchestrator paired with a System 1 VLA leader."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from robot_agent.sim.units import JOINT_NAMES

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

_SYSTEM_PROMPT = (
    "You are System 2, the visual task orchestrator for a 6-DOF SO-101 tabletop robot arm. "
    "You receive the live overhead scene camera image, the wrist camera image, the overall task "
    "instruction, elapsed time, current joint positions, and previous subtasks. "
    "Inspect the images carefully to see what is on the table, what is already in the container, "
    "and what the gripper is near. Output ONE concise, concrete low-level instruction for the "
    "System 1 VLA policy to execute next "
    "(for example: 'Pick up the strawberry and place it into the brown box.'). "
    "Respond with strict JSON only: "
    '{"subtask": "<short imperative instruction>", "done": false, "reason": "<brief visual reason>"}'
)


@dataclass(frozen=True)
class DeepSeekPlan:
    """Single planning decision returned by DeepSeek System 2."""

    subtask: str
    done: bool
    reason: str


def encode_camera_jpeg_data_url(image: np.ndarray, *, quality: int = 85) -> str:
    """Encode an HxWx3 uint8 RGB array as a compact base64 JPEG data URL."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_camera_images(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return all RGB camera frames present in ``obs`` (preserving scene/wrist order)."""
    preferred = ("scene", "wrist")
    out: dict[str, np.ndarray] = {}
    for name in preferred:
        val = obs.get(name)
        if isinstance(val, np.ndarray) and val.ndim == 3:
            out[name] = val
    for key, val in obs.items():
        if key not in out and isinstance(val, np.ndarray) and val.ndim == 3:
            out[key] = val
    return out


class DeepSeekPlanner:
    """Thin stdlib multimodal client for DeepSeek's OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 25.0,
        include_images: bool = True,
        jpeg_quality: int = 85,
        transport: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        self._base_url = (
            base_url
            if base_url is not None
            else os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)
        ).rstrip("/")
        self._model = (
            model
            if model is not None
            else os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        )
        self._timeout_s = float(timeout_s)
        self._include_images = bool(include_images)
        self._jpeg_quality = int(jpeg_quality)
        self._transport = transport

        if not self._api_key and self._transport is None:
            raise RuntimeError(
                "Missing DEEPSEEK_API_KEY environment variable. Set it in your shell before running:\n"
                "  export DEEPSEEK_API_KEY='sk-...'"
            )

    @property
    def model(self) -> str:
        """Configured DeepSeek model name."""
        return self._model

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, headers, payload)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _build_user_content(
        self,
        *,
        user_text: str,
        camera_images: dict[str, np.ndarray] | None,
    ) -> str | list[dict[str, Any]]:
        if not self._include_images or not camera_images:
            return user_text
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for cam_name, img in camera_images.items():
            parts.append({"type": "text", "text": f"Camera view: {cam_name}"})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_camera_jpeg_data_url(img, quality=self._jpeg_quality)
                    },
                }
            )
        return parts

    def next_subtask(
        self,
        *,
        task_instruction: str,
        elapsed_s: float,
        joint_summary: str,
        history: list[str],
        camera_images: dict[str, np.ndarray] | None = None,
    ) -> DeepSeekPlan:
        """Ask DeepSeek (with live camera images + joints) for the next low-level subtask."""
        history_text = ", ".join(history[-6:]) if history else "none yet"
        user_text = (
            f"Overall task: {task_instruction}\n"
            f"Elapsed time: {elapsed_s:.1f}s\n"
            f"Current joints (LeRobot units): {joint_summary}\n"
            f"Previous subtasks issued: {history_text}\n"
            "Inspect the camera views and return the next single-step subtask JSON."
        )
        url = f"{self._base_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        user_content = self._build_user_content(user_text=user_text, camera_images=camera_images)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.2,
            "max_tokens": 160,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = self._post_json(url, headers, payload)
        except urllib.error.HTTPError as exc:
            # If the configured endpoint/model is text-only and rejects image_url with HTTP 400,
            # fall back once to text-only so the rollout can still run instead of crashing.
            if exc.code == 400 and isinstance(user_content, list):
                payload["messages"][1]["content"] = user_text
                resp = self._post_json(url, headers, payload)
            else:
                raise
        content = resp["choices"][0]["message"]["content"]
        return _parse_plan(content, fallback=task_instruction)


def _parse_plan(raw_content: str, fallback: str) -> DeepSeekPlan:
    text = raw_content.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        subtask = str(parsed.get("subtask", "")).strip() or fallback
        done = bool(parsed.get("done", False))
        reason = str(parsed.get("reason", "")).strip()
        return DeepSeekPlan(subtask=subtask, done=done, reason=reason)
    except (json.JSONDecodeError, TypeError, AttributeError):
        return DeepSeekPlan(subtask=text or fallback, done=False, reason="plain-text fallback")


class DeepSeekSmolVLALeader:
    """Hierarchical System 2 (multimodal DeepSeek API) + System 1 (SmolVLA) leader.

    Sends live ``scene`` and ``wrist`` camera images + joint positions from
    ``obs_provider`` to DeepSeek on a slow cadence (default every 6 s), while
    SmolVLA runs continuously at 30 Hz on the GPU. Never accesses privileged
    object poses.
    """

    def __init__(
        self,
        planner: DeepSeekPlanner,
        vla: Any,
        obs_provider: Callable[[], dict[str, Any]],
        task_instruction: str,
        *,
        replan_interval_s: float = 6.0,
        on_phase: Callable[[float, str, str], None] | None = None,
    ) -> None:
        self._planner = planner
        self._vla = vla
        self._obs_provider = obs_provider
        self._task_instruction = task_instruction
        self._replan_interval_s = max(0.5, float(replan_interval_s))
        self._on_phase = on_phase
        self._next_plan_t: float = 0.0
        self._history: list[str] = []

    def reset(self) -> None:
        """Reset both System 2 history and System 1 VLA state."""
        self._next_plan_t = 0.0
        self._history = []
        self._vla.reset()

    @property
    def last_chunk(self) -> np.ndarray | None:
        """Forward the underlying VLA's most recent ``(H, 6)`` action chunk."""
        return getattr(self._vla, "last_chunk", None)

    @property
    def pending_chunk(self) -> np.ndarray | None:
        """Forward the remaining unexecuted steps of the underlying VLA chunk."""
        return getattr(self._vla, "pending_chunk", None)

    @property
    def chunk_index(self) -> int:
        """Forward the underlying VLA's 1-based chunk counter."""
        return int(getattr(self._vla, "chunk_index", 0))

    @property
    def chunk_step(self) -> int:
        """Forward how many steps of the current chunk have been executed."""
        return int(getattr(self._vla, "chunk_step", 0))

    @property
    def last_inference_ms(self) -> float:
        """Forward the underlying VLA's last chunk inference time in milliseconds."""
        return float(getattr(self._vla, "last_inference_ms", 0.0))

    def _joint_summary(self, obs: dict[str, Any]) -> str:
        parts = [f"{j}={float(obs[f'{j}.pos']):.1f}" for j in JOINT_NAMES if f"{j}.pos" in obs]
        return ", ".join(parts)

    def get_action(self, t: float) -> dict[str, float]:
        """Periodically replan with visual DeepSeek, then step SmolVLA for the 30 Hz action."""
        if t >= self._next_plan_t:
            obs = self._obs_provider()
            cameras = extract_camera_images(obs)
            try:
                plan = self._planner.next_subtask(
                    task_instruction=self._task_instruction,
                    elapsed_s=t,
                    joint_summary=self._joint_summary(obs),
                    history=self._history,
                    camera_images=cameras,
                )
                self._history.append(plan.subtask)
                self._vla.set_instruction(plan.subtask, t=t)
                if self._on_phase is not None:
                    detail = f"{plan.subtask} ({plan.reason})" if plan.reason else plan.subtask
                    self._on_phase(t, "deepseek", detail)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                if self._on_phase is not None:
                    self._on_phase(t, "deepseek", f"replan error (keeping previous): {exc}")
            self._next_plan_t = t + self._replan_interval_s

        return self._vla.get_action(t)
