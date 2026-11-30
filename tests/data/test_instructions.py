"""The shared instruction menu builds the exact training prompts."""

from __future__ import annotations

from robot_agent.data.instructions import load_menu, object_label
from robot_agent.data.raw_record import PHASES

TASK = "Pack the plum and the foam brick into the box."


def test_three_label_levels_for_one_frame() -> None:
    menu = load_menu()
    assert menu.label("task", TASK, "descend", "plum") == f"Task: {TASK}"
    assert (
        menu.label("object", TASK, "descend", "plum")
        == f"Task: {TASK} Step: Pick up the plum and place it into the box."
    )
    assert menu.label("action", TASK, "descend", "plum") == f"Task: {TASK} Step: Lower to the plum."


def test_object_names_are_spoken() -> None:
    menu = load_menu()
    assert object_label("foam_brick") == "foam brick"
    assert menu.step_text("action", "approach", "foam_brick") == "Move above the foam brick."


def test_every_teacher_phase_is_covered_or_deliberately_unlabelled() -> None:
    menu = load_menu()
    unlabelled = {"idle", "done"}
    for phase in PHASES:
        if phase in unlabelled:
            assert menu.step_text("action", phase, "plum") is None
        else:
            assert menu.step_text("action", phase, "plum") is not None, phase


def test_home_has_a_step_at_both_levels_and_no_object() -> None:
    menu = load_menu()
    assert menu.step_text("object", "home", None) == "Go home."
    assert menu.step_text("action", "home", None) == "Go home."


def test_all_steps_is_the_runtime_menu() -> None:
    steps = load_menu().all_steps(["plum", "foam_brick"])
    assert "Pick up the foam brick and place it into the box." in steps
    assert "Lower to the plum." in steps
    assert "Close the gripper." in steps
    assert len(steps) == len(set(steps))
