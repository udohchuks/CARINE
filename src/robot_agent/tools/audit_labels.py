"""Draw labels on sampled frames of a raw record so a person can check them (``audit-labels``).

For each sampled frame it shows the scene and wrist images side by side, with the phase,
the object, the three label levels and the gripper servo signals written underneath.
Frames are taken at every phase change plus a few random ones.

Example::

    uv run audit-labels outputs/raw/local_test/order_packing_continuous_seed01000 --n 16
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from robot_agent.data.instructions import LEVELS, load_menu
from robot_agent.data.raw_record import RawRun, load_raw_run
from robot_agent.data.video_frames import read_frames


def _frame_image(run: RawRun, cam: str, index: int, size: tuple[int, int]) -> Image.Image:
    fps = float(run.meta.get("fps", 30))
    return Image.fromarray(read_frames(run.run_dir / f"{cam}.mp4", index, 1, size, fps)[0])


def _pick_frames(run: RawRun, n: int, seed: int) -> list[int]:
    phase = run.frames["phase_id"]
    obj = run.frames["obj_id"]
    changes = [0] + [i for i in range(1, len(phase)) if phase[i] != phase[i - 1] or obj[i] != obj[i - 1]]
    picked = list(dict.fromkeys(changes))
    rng = random.Random(seed)
    picked_set = set(picked)
    others = [i for i in range(len(phase)) if i not in picked_set]
    rng.shuffle(others)
    picked += others[: max(0, n - len(picked))]
    return sorted(picked)[: max(n, len(changes))]


def audit_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw labels on sampled frames of a raw record.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--n", type=int, default=16, help="Minimum number of frames to sample.")
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: <run_dir>/audit).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    run = load_raw_run(args.run_dir)
    menu = load_menu()
    out = args.out or (args.run_dir / "audit")
    out.mkdir(parents=True, exist_ok=True)
    task = run.meta["instruction"]
    cams = run.meta["cameras"]
    size = (640, 480)
    lines_out: list[str] = []

    for i in _pick_frames(run, args.n, args.seed):
        phase, obj = run.phase_at(i), run.object_at(i)
        f = run.frames
        text = [
            f"frame {i}  t={f['t'][i]:.2f}s  phase={phase}  object={obj}  retry={int(f['retry'][i])}",
            f"gripper cmd={f['gripper_cmd'][i]:.1f} actual={f['gripper_actual'][i]:.1f} force={f['gripper_force'][i]:.2f}",
        ]
        for level in LEVELS:
            text.append(f"[{level}] {menu.label(level, task, phase, obj)}")
        held = [n for n, g in zip(run.items, f["in_gripper"][i], strict=True) if g]
        boxed = [n for n, b in zip(run.items, f["in_box"][i], strict=True) if b]
        text.append(f"in gripper={held}  in box={boxed}")
        lines_out.append(" | ".join(text))

        tiles = [_frame_image(run, cam, i, size) for cam in cams]
        canvas = Image.new("RGB", (size[0] * len(tiles), size[1] + 22 * len(text) + 10), (255, 255, 255))
        for k, tile in enumerate(tiles):
            canvas.paste(tile, (k * size[0], 0))
        draw = ImageDraw.Draw(canvas)
        for k, line in enumerate(text):
            draw.text((8, size[1] + 6 + 22 * k), line, fill=(0, 0, 0))
        canvas.save(out / f"frame_{i:05d}_{phase}.png")

    (out / "labels.txt").write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines_out)} audit frames to {out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``audit-labels``."""
    raise SystemExit(audit_cli(argv))


if __name__ == "__main__":
    sys.exit(audit_cli())
