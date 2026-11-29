"""Paper-ready image and structured metadata archive for simulation and VLA runs.

Every captured frame is saved with both the untouched raw image and any
projected/annotated overlay, paired with a JSON sidecar and appended to an
``index.jsonl`` manifest so every figure is traceable and reproducible.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _git_info(cwd: Path | None = None) -> tuple[str, bool]:
    """Return ``(short_sha, is_dirty)`` for the repository, or ``('unknown', False)``."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return sha or "unknown", bool(status)
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def _sanitize_slug(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "run"


class FigureArchive:
    """Saves labeled raw + projected camera PNGs with paired JSON metadata."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        run_id: str | None = None,
        common_meta: dict[str, Any] | None = None,
        repo_dir: Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = _sanitize_slug(run_id) if run_id else stamp
        self.run_dir = self.root_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "index.jsonl"

        git_commit, git_dirty = _git_info(repo_dir)
        self._base_meta: dict[str, Any] = {
            "run_id": self.run_id,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        }
        if common_meta:
            self._base_meta.update(common_meta)
        self._count = 0

    @property
    def count(self) -> int:
        """Number of figures saved in this archive session."""
        return self._count

    def save_figure(
        self,
        *,
        scene_raw: np.ndarray,
        scene_projected: np.ndarray | None = None,
        wrist_raw: np.ndarray | None = None,
        tag: str = "frame",
        sim_time_s: float = 0.0,
        tick: int = 0,
        chunk_index: int = 0,
        chunk_step: int = 0,
        caption: str = "",
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write raw/projected/wrist PNGs, JSON sidecar, and append to ``index.jsonl``."""
        self._count += 1
        stem = f"{self._count:04d}_{_sanitize_slug(tag)}_t{sim_time_s:05.1f}s".replace(".", "p")
        files: dict[str, str] = {}

        raw_path = self.run_dir / f"{stem}_raw.png"
        Image.fromarray(np.ascontiguousarray(scene_raw, dtype=np.uint8)).save(raw_path)
        files["scene_raw"] = str(raw_path.relative_to(self.root_dir).as_posix())

        if scene_projected is not None:
            proj_path = self.run_dir / f"{stem}_projected.png"
            Image.fromarray(np.ascontiguousarray(scene_projected, dtype=np.uint8)).save(proj_path)
            files["scene_projected"] = str(proj_path.relative_to(self.root_dir).as_posix())

        if wrist_raw is not None:
            wrist_path = self.run_dir / f"{stem}_wrist.png"
            Image.fromarray(np.ascontiguousarray(wrist_raw, dtype=np.uint8)).save(wrist_path)
            files["wrist_raw"] = str(wrist_path.relative_to(self.root_dir).as_posix())

        meta_path = self.run_dir / f"{stem}.json"
        files["metadata"] = str(meta_path.relative_to(self.root_dir).as_posix())

        h, w = int(scene_raw.shape[0]), int(scene_raw.shape[1])
        record: dict[str, Any] = {
            **self._base_meta,
            "figure_id": f"{self.run_id}/{stem}",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "tag": tag,
            "sim_time_s": round(float(sim_time_s), 3),
            "tick": int(tick),
            "chunk_index": int(chunk_index),
            "chunk_step": int(chunk_step),
            "resolution": [w, h],
            "caption": caption,
            "files": files,
        }
        if extra_meta:
            record.update(extra_meta)

        meta_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, allow_nan=False) + "\n")

        return record
