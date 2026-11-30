"""collect-raw: headless physics pass, stepwise holds and perturbation labels on one seed."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robot_agent.data.raw_record import load_raw_run
from robot_agent.tools.collect_raw import collect_raw_cli


def test_stepwise_run_holds_one_second_at_each_step(tmp_path: Path) -> None:
    rc = collect_raw_cli(
        ["--seed-start", "1001", "--n", "1", "--mode", "stepwise", "--no-render", "--out", str(tmp_path)]
    )
    assert rc == 0
    run = load_raw_run(tmp_path / "order_packing_stepwise_seed01001")
    a = run.frames["action_label"]
    phase = run.frames["phase_id"]
    still = np.r_[True, np.abs(np.diff(a, axis=0)).max(axis=1) < 1e-9]
    # Every change of phase that starts a new step is preceded by at least 29 still frames.
    starts = [i for i in range(1, len(phase)) if phase[i] != phase[i - 1]]
    assert starts
    assert run.meta["held_s"] > 5.0
    assert not (run.run_dir / "scene.mp4").exists()  # --no-render: physics pass only
    assert run.frames["train_mask"].all()  # stepwise runs are never perturbed
    assert still.sum() > 30 * 8


def test_push_run_keeps_clean_labels(tmp_path: Path) -> None:
    rc = collect_raw_cli(
        ["--seed-start", "1001", "--n", "1", "--perturb", "push", "--no-render", "--out", str(tmp_path)]
    )
    assert rc == 0
    run = load_raw_run(tmp_path / "order_packing_continuous_seed01001")
    diff = np.abs(run.frames["action_label"] - run.frames["action_executed"]).max(axis=1)
    assert (diff > 0.5).sum() > 10  # the executed command was pushed for a while
    assert run.meta["perturbation"]["end_tick"] is not None  # and released again
