"""The shared instruction menu and the labels built from it.

One menu file (``configs/instructions.yaml``) feeds both the data labeller and the runtime
harness, so training labels and System 2's runtime instructions can never drift apart.

Example: at a frame where the teacher is in phase ``descend`` on the plum, for the task
"Pack the plum and the strawberry into the box.", the three labels are::

    task only:   "Task: Pack the plum and the strawberry into the box."
    object step: "Task: Pack the plum and the strawberry into the box. Step: Pick up the plum and place it into the box."
    action step: "Task: Pack the plum and the strawberry into the box. Step: Lower to the plum."
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from robot_agent.sim.config import resolve_path

DEFAULT_INSTRUCTIONS = Path("configs/instructions.yaml")

LEVELS = ("task", "object", "action")


def object_label(name: str) -> str:
    """Catalog name to spoken name, e.g. ``foam_brick`` -> ``foam brick``."""
    return name.replace("_", " ")


@dataclass(frozen=True)
class InstructionMenu:
    """Templates for the task, object-step and action-step levels."""

    task_only: str
    task_and_step: str
    object_step: str
    action_steps: dict[str, str]
    object_phases: frozenset[str]
    home_phase: str

    def step_text(self, level: str, phase: str, obj: str | None) -> str | None:
        """Return the step text for a frame, or None when the level has no step there."""
        if level == "task":
            return None
        if level == "object":
            if phase == self.home_phase:
                return self.action_steps[self.home_phase]
            if phase in self.object_phases and obj is not None:
                return self.object_step.format(obj=object_label(obj))
            return None
        if level == "action":
            template = self.action_steps.get(phase)
            if template is None:
                return None
            if "{obj}" in template:
                if obj is None:
                    return None
                return template.format(obj=object_label(obj))
            return template
        raise ValueError(f"Unknown label level {level!r}; expected one of {LEVELS}")

    def prompt(self, task: str, step: str | None) -> str:
        """Build the prompt SmolVLA sees: task only, or task plus the current step."""
        if step is None:
            return self.task_only.format(task=task)
        return self.task_and_step.format(task=task, step=step)

    def label(self, level: str, task: str, phase: str, obj: str | None) -> str:
        """Full prompt for one frame at one label level."""
        return self.prompt(task, self.step_text(level, phase, obj))

    def all_steps(self, objects: list[str]) -> list[str]:
        """Every step string the menu can produce for these objects (the runtime menu)."""
        out: list[str] = []
        for obj in objects:
            out.append(self.object_step.format(obj=object_label(obj)))
        for template in dict.fromkeys(self.action_steps.values()):
            if "{obj}" in template:
                out.extend(template.format(obj=object_label(o)) for o in objects)
            else:
                out.append(template)
        return list(dict.fromkeys(out))


def load_menu(path: str | Path | None = None) -> InstructionMenu:
    """Load the instruction menu from YAML."""
    cfg_path = resolve_path(DEFAULT_INSTRUCTIONS if path is None else path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Instruction menu root must be a mapping")
    prompt = raw["prompt"]
    return InstructionMenu(
        task_only=str(prompt["task_only"]),
        task_and_step=str(prompt["task_and_step"]),
        object_step=str(raw["object_step"]),
        action_steps={str(k): str(v) for k, v in raw["action_steps"].items()},
        object_phases=frozenset(str(p) for p in raw["object_phases"]),
        home_phase=str(raw["home_phase"]),
    )
