"""Tests for the headless run-task CLI tool, viewer URL builder, and optional Rerun recording."""

from pathlib import Path

import pytest

from robot_agent.tools.run_task import run_episode_cli
from robot_agent.viz.rerun_view import RerunStream, rerun_available


def test_run_task_order_kitting_seed_3_succeeds_without_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rc = run_episode_cli(
        [
            "--task",
            "order_kitting",
            "--seed",
            "3",
            "--leader",
            "teacher",
        ]
    )
    assert rc == 0
    # Nothing must be written when --save is omitted.
    assert list(tmp_path.iterdir()) == []


def test_run_task_hold_leader_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rc = run_episode_cli(
        [
            "--task",
            "order_kitting",
            "--seed",
            "3",
            "--leader",
            "hold",
            "--max-seconds",
            "0.2",
        ]
    )
    assert rc == 1
    assert list(tmp_path.iterdir()) == []


def test_rerun_viewer_url_local_and_runpod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    local_url = RerunStream._build_viewer_url(9090, 9876, "rerun+http://127.0.0.1:9876/proxy")
    assert local_url.startswith("http://localhost:9090/?url=")
    assert "127.0.0.1" in local_url
    assert RerunStream._cors_origins(9090) == []

    monkeypatch.setenv("RUNPOD_POD_ID", "examplepod123")
    pod_url = RerunStream._build_viewer_url(9090, 9876, "rerun+http://127.0.0.1:9876/proxy")
    assert pod_url.startswith("https://examplepod123-9090.proxy.runpod.net/?url=")
    assert "examplepod123-9876.proxy.runpod.net" in pod_url
    assert RerunStream._cors_origins(9090) == ["https://examplepod123-9090.proxy.runpod.net"]


def test_run_task_saves_rrd_when_requested(tmp_path: Path) -> None:
    if not rerun_available():
        pytest.skip("rerun-sdk (viz extra) not installed in this environment")

    rrd_path = tmp_path / "out" / "sample.rrd"
    rc = run_episode_cli(
        [
            "--task",
            "order_kitting",
            "--seed",
            "3",
            "--leader",
            "hold",
            "--max-seconds",
            "0.2",
            "--save",
            str(rrd_path),
        ]
    )
    assert rc == 1
    assert rrd_path.is_file()
    assert rrd_path.stat().st_size > 0


def test_rerun_stream_serve_web_and_save_simultaneously(tmp_path: Path) -> None:
    if not rerun_available():
        pytest.skip("rerun-sdk (viz extra) not installed in this environment")

    rrd_path = tmp_path / "both.rrd"
    stream = RerunStream(
        app_id="test_simultaneous",
        serve_web=True,
        web_port=19090,
        grpc_port=19876,
        save_path=rrd_path,
    )
    try:
        assert stream.web_url is not None and "19090" in stream.web_url
        stream.log_step(
            t=0.0,
            obs={"shoulder_pan.pos": 1.0},
            action={"shoulder_pan.pos": 1.5},
            score_text="t=0.0s",
            phase_text="test",
            instruction="test instruction",
        )
    finally:
        stream.close()
    assert rrd_path.is_file()
    assert rrd_path.stat().st_size > 0
