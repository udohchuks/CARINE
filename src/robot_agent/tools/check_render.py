"""Verify headless or local MuJoCo camera rendering and measure FPS."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time


def _gpu_name() -> str | None:
    """Return the first GPU name from ``nvidia-smi`` if available, else None."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        line = out.strip().splitlines()[0].strip() if out.strip() else ""
        return line or None
    except Exception:  # noqa: BLE001
        return None


def configure_gl(gl: str) -> str:
    """Set ``MUJOCO_GL`` before importing MuJoCo and return the selected backend label."""
    if gl != "auto":
        os.environ["MUJOCO_GL"] = gl
        return gl

    existing = os.environ.get("MUJOCO_GL")
    if existing:
        return existing

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"

    return "default"


def _benchmark_cameras(n_frames: int) -> dict[str, tuple[tuple[int, int], float]]:
    """Build the default scene and render each camera ``n_frames`` times."""
    import mujoco

    from robot_agent.sim.config import load_scene_config
    from robot_agent.sim.render import make_renderer
    from robot_agent.sim.scene import build_model

    cfg = load_scene_config()
    model = build_model(cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = make_renderer(cfg, model)
    results: dict[str, tuple[tuple[int, int], float]] = {}
    try:
        for cam_name in cfg.cameras:
            # Warm-up frame so shader compilation does not skew FPS.
            img = renderer.render(data, cam_name)
            h, w = int(img.shape[0]), int(img.shape[1])
            t0 = time.perf_counter()
            for _ in range(n_frames):
                renderer.render(data, cam_name)
            elapsed = max(time.perf_counter() - t0, 1e-9)
            results[cam_name] = ((w, h), n_frames / elapsed)
    finally:
        if hasattr(renderer, "close"):
            renderer.close()
    return results


def _run_subprocess_check(backend: str, n_frames: int) -> bool:
    """Test a specific MUJOCO_GL backend in a fresh Python process (for auto fallback)."""
    env = dict(os.environ)
    env["MUJOCO_GL"] = backend
    proc = subprocess.run(
        [sys.executable, "-m", "robot_agent.tools.check_render", "--gl", backend, "--frames", str(n_frames)],
        env=env,
        check=False,
    )
    return proc.returncode == 0


def main(argv: list[str] | None = None) -> None:
    """Benchmark MuJoCo offscreen camera rendering without saving any files."""
    parser = argparse.ArgumentParser(description="Check MuJoCo offscreen camera rendering.")
    parser.add_argument(
        "--gl",
        choices=("auto", "egl", "osmesa", "glfw"),
        default="auto",
        help="MuJoCo OpenGL backend (default: auto; tries egl then osmesa on headless Linux).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=100,
        help="Number of frames to render per camera (default: 100).",
    )
    args = parser.parse_args(argv)

    # On headless Linux with --gl auto, try egl first in a clean subprocess, falling back to osmesa.
    if (
        args.gl == "auto"
        and sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("MUJOCO_GL")
    ):
        if _run_subprocess_check("egl", args.frames):
            return
        print("EGL failed on headless Linux; falling back to OSMesa (CPU rendering)...", flush=True)
        if _run_subprocess_check("osmesa", args.frames):
            return
        raise SystemExit(1)

    backend = configure_gl(args.gl)
    gpu = _gpu_name()
    try:
        results = _benchmark_cameras(args.frames)
    except Exception as exc:
        print(f"Render check FAILED (backend={backend}): {exc}", file=sys.stderr)
        print("Fixes:", file=sys.stderr)
        print(
            "  - On a Linux GPU pod: set NVIDIA_DRIVER_CAPABILITIES=all and install libegl1 libgl1.",
            file=sys.stderr,
        )
        print(
            "  - Fallback (slow CPU rendering): install libosmesa6 and run with --gl osmesa.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    gpu_label = gpu if gpu is not None else "none detected"
    print(f"Backend: {backend}")
    print(f"GPU:     {gpu_label}")
    for cam_name, ((w, h), fps) in results.items():
        print(f"Camera {cam_name:8s}: {w}x{h}  {fps:6.1f} FPS ({args.frames} frames)")


if __name__ == "__main__":
    main()
