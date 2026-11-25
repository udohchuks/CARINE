"""Hold the viewer on the first frame before the simulation starts."""

from __future__ import annotations

import argparse
import time

import mujoco.viewer

DEFAULT_START_DELAY_S = 3.0  # wall-clock seconds; gives the window time to open
_REFRESH_S = 1.0 / 30.0  # redraw rate while waiting


def hold_before_start(viewer: mujoco.viewer.Handle, delay_s: float) -> bool:
    """Show the scene without stepping physics for ``delay_s`` seconds.

    Returns False if the window was closed during the wait.
    """
    if delay_s <= 0.0:
        return viewer.is_running()
    print(f"Starting in {delay_s:.1f} s...")
    end = time.perf_counter() + delay_s
    while viewer.is_running() and time.perf_counter() < end:
        viewer.sync()
        time.sleep(_REFRESH_S)
    return viewer.is_running()


def add_start_delay_arg(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--start-delay`` option to a viewer tool's parser."""
    parser.add_argument(
        "--start-delay",
        type=float,
        default=DEFAULT_START_DELAY_S,
        help=(
            "Seconds to show the scene before the simulation starts "
            f"(default: {DEFAULT_START_DELAY_S:g}; use 0 for no wait)."
        ),
    )
