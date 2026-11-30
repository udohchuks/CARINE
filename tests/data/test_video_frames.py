"""The shared video reader must return exactly the requested frames."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from robot_agent.data.video_frames import iter_frames, read_frames
from robot_agent.viz.video import VideoRecorder

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SIZE = (64, 48)


def _frame(k: int) -> np.ndarray:
    """Encode the frame number in two flat colour channels (robust to compression)."""
    img = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    img[..., 0] = (k % 16) * 16 + 8
    img[..., 1] = (k // 16) * 16 + 8
    return img


def _decode(img: np.ndarray) -> int:
    r = round((float(img[..., 0].mean()) - 8) / 16)
    g = round((float(img[..., 1].mean()) - 8) / 16)
    return g * 16 + r


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("vid") / "frames.mp4"
    rec = VideoRecorder(path, fps=30)
    for k in range(120):
        rec.write(_frame(k))
    saved = rec.close()
    if saved is None or saved.suffix != ".mp4":
        pytest.skip("ffmpeg MP4 backend not available")
    return saved


def test_read_single_frames_are_exact(video: Path) -> None:
    for k in [0, 1, 2, 5, 8, 29, 30, 31, 62, 89, 118, 119]:
        assert _decode(read_frames(video, k, 1, SIZE, 30.0)[0]) == k


def test_read_range_is_exact(video: Path) -> None:
    frames = read_frames(video, 40, 25, SIZE, 30.0)
    assert [_decode(f) for f in frames] == list(range(40, 65))


def test_iter_frames_in_order(video: Path) -> None:
    assert [_decode(f) for f in iter_frames(video, SIZE)] == list(range(120))
