"""Lightweight 30 FPS MP4 video recorder for headless rollouts (ffmpeg / PyAV / GIF fallback)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def compose_side_by_side(primary: np.ndarray, secondary: np.ndarray | None = None) -> np.ndarray:
    """Place ``primary`` (scene) and optional ``secondary`` (wrist) side by side as uint8 RGB."""
    left = np.ascontiguousarray(primary, dtype=np.uint8)
    if secondary is None:
        return left
    right = np.ascontiguousarray(secondary, dtype=np.uint8)
    if right.shape[0] != left.shape[0]:
        new_w = max(1, round(right.shape[1] * (left.shape[0] / right.shape[0])))
        right = np.asarray(
            Image.fromarray(right).resize((new_w, left.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    return np.concatenate([left, right], axis=1)


class VideoRecorder:
    """Streams RGB frames to an H.264 MP4 via ``ffmpeg`` (with PyAV or GIF fallback)."""

    def __init__(self, path: str | Path, *, fps: int = 30) -> None:
        self._requested_path = Path(path)
        self._requested_path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = max(1, int(fps))
        self._ffmpeg_bin = shutil.which("ffmpeg")
        self._proc: subprocess.Popen[bytes] | None = None
        self._av_container = None
        self._av_stream = None
        self._gif_frames: list[Image.Image] = []
        self._frame_size: tuple[int, int] | None = None  # (width, height)
        self._frame_count = 0
        self._backend = "none"
        self._actual_path = self._requested_path

    @property
    def path(self) -> Path:
        """Actual output file path (``.mp4`` or ``.gif`` on fallback)."""
        return self._actual_path

    @property
    def frame_count(self) -> int:
        """Number of frames written so far."""
        return self._frame_count

    @property
    def backend(self) -> str:
        """Active encoder backend (``ffmpeg``, ``pyav``, ``gif``, or ``none``)."""
        return self._backend

    def _init_writer(self, width: int, height: int) -> None:
        # Ensure even dimensions for yuv420p H.264 compatibility.
        w = width - (width % 2)
        h = height - (height % 2)
        self._frame_size = (w, h)

        if self._ffmpeg_bin is not None:
            cmd = [
                self._ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(self._fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-movflags",
                "+faststart",
                str(self._actual_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self._backend = "ffmpeg"
            return

        try:
            import av  # type: ignore[import-not-found]

            self._av_container = av.open(str(self._actual_path), mode="w")
            stream = self._av_container.add_stream("h264", rate=self._fps)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            self._av_stream = stream
            self._backend = "pyav"
            return
        except (ImportError, OSError, RuntimeError):
            self._av_container = None
            self._av_stream = None

        self._actual_path = self._requested_path.with_suffix(".gif")
        self._backend = "gif"

    def write(self, frame: np.ndarray) -> None:
        """Append one ``(H, W, 3)`` uint8 RGB frame."""
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if self._frame_size is None:
            self._init_writer(w, h)
        assert self._frame_size is not None
        tw, th = self._frame_size
        if w != tw or h != th:
            arr = np.ascontiguousarray(arr[:th, :tw, :])

        if self._backend == "ffmpeg" and self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(arr.tobytes())
        elif self._backend == "pyav" and self._av_container is not None and self._av_stream is not None:
            import av  # type: ignore[import-not-found]

            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in self._av_stream.encode(vf):
                self._av_container.mux(pkt)
        elif self._backend == "gif" and self._frame_count % max(1, self._fps // 6) == 0:
            # Keep GIF fallback lightweight (~6 fps).
            self._gif_frames.append(Image.fromarray(arr))

        self._frame_count += 1

    def close(self) -> Path | None:
        """Finalize and flush the video file; returns the output path if frames were written."""
        if self._backend == "ffmpeg" and self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=30)
            self._proc = None
        elif self._backend == "pyav" and self._av_container is not None and self._av_stream is not None:
            for pkt in self._av_stream.encode():
                self._av_container.mux(pkt)
            self._av_container.close()
            self._av_container = None
            self._av_stream = None
        elif self._backend == "gif" and self._gif_frames:
            self._gif_frames[0].save(
                self._actual_path,
                save_all=True,
                append_images=self._gif_frames[1:],
                duration=int(1000 / 6),
                loop=0,
            )
            self._gif_frames.clear()

        return self._actual_path if self._frame_count > 0 else None
