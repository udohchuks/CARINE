"""Frame-exact reading of raw-record videos with the ffmpeg command-line tool.

Frame ``k`` of a constant-rate video has timestamp ``k / fps``. Seeking to exactly that
time is fragile: a timestamp rounded up by a microsecond lands on frame ``k + 1``. So the
reader seeks to the midpoint before the wanted frame, ``(k - 0.5) / fps``; the first frame
at or after that time is always frame ``k``.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg is required to read the raw record videos")
    return exe


def read_frames(video: str | Path, start: int, count: int, size: tuple[int, int], fps: float) -> np.ndarray:
    """Return frames ``start .. start + count - 1`` as an array of shape (count, h, w, 3)."""
    w, h = size
    seek = max(0.0, (start - 0.5) / fps)
    cmd = [
        _ffmpeg(), "-v", "error", "-ss", f"{seek:.6f}", "-i", str(video),
        "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8)
    got = frames.size // (w * h * 3)
    if got < count:
        raise RuntimeError(f"{video}: wanted {count} frames from frame {start}, decoded {got}")
    return frames[: count * w * h * 3].reshape(count, h, w, 3)


def iter_frames(video: str | Path, size: tuple[int, int]) -> Iterator[np.ndarray]:
    """Yield every frame of a video in order."""
    w, h = size
    nbytes = w * h * 3
    cmd = [_ffmpeg(), "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        finally:
            proc.stdout.close()
            proc.kill()
