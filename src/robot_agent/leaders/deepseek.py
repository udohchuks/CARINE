"""DeepSeek (System 2) API orchestrator paired with a System 1 VLA leader."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from robot_agent.sim.units import JOINT_NAMES

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

_SYSTEM_PROMPT = (
    "You are System 2, the high-level robotic task orchestrator for a 6-DOF SO-101 tabletop arm. "
    "Given the user's task instruction, elapsed time, joint summary, and previous subtasks, output "
    "ONE concise, concrete low-level instruction for the System 1 VLA policy to execute next "
    "(for example: 'Pick up the strawberry and place it into the brown box.'). "
    "Respond with strict JSON only: "
    '{"subtask": "<short imperative instruction>", "done": false, "reason": "<brief reason>"}'
)


@dataclass(frozen=True)
class DeepSeekPlan:
    """Single planning decision returned by DeepSeek System 2."""

    subtask: str
    done: bool
    reason: str


class DeepSeekPlanner:
    """Thin stdlib client for DeepSeek's OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 20.0,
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

    def next_subtask(
        self,
        *,
        task_instruction: str,
        elapsed_s: float,
        joint_summary: str,
        history: list[str],
    ) -> DeepSeekPlan:
        """Ask DeepSeek for the next low-level subtask instruction."""
        history_text = ", ".join(history[-6:]) if history else "none yet"
        user_msg = (
            f"Overall task: {task_instruction}\n"
            f"Elapsed time: {elapsed_s:.1f}s\n"
            f"Current joints (LeRobot units): {joint_summary}\n"
            f"Previous subtasks issued: {history_text}\n"
            "Return the next single-step subtask JSON."
        )
        url = f"{self._base_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.2,
            "max_tokens": 160,
            "response_format": {"type": "json_object"},
        }
        resp = self._post_json(url, headers, payload)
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
    """Hierarchical System 2 (DeepSeek API) + System 1 (SmolVLA) leader.

    Calls DeepSeek on a slow cadence (default every 6 s) to keep API cost and
    latency negligible, while SmolVLA runs continuously at 30 Hz on the GPU.
    Never accesses privileged object poses.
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

    def _joint_summary(self, obs: dict[str, Any]) -> str:
        parts = [f"{j}={float(obs[f'{j}.pos']):.1f}" for j in JOINT_NAMES if f"{j}.pos" in obs]
        return ", ".join(parts)

    def get_action(self, t: float) -> dict[str, float]:
        """Periodically replan with DeepSeek, then step SmolVLA for the 30 Hz action."""
        if t >= self._next_plan_t:
            obs = self._obs_provider()
            try:
                plan = self._planner.next_subtask(
                    task_instruction=self._task_instruction,
                    elapsed_s=t,
                    joint_summary=self._joint_summary(obs),
                    history=self._history,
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
