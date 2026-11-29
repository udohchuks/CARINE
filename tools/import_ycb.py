"""Import official YCB Object Set scans (google_16k, CC-BY 4.0) for MuJoCo.

Downloads ``<ycb_name>_google_16k.tgz`` from the official YCB S3 bucket,
extracts ``textured.obj`` and ``texture_map.png``, centres vertices on the
bounding box, computes volume, and writes ``meta.yaml`` in the same format
used by ``robot_agent.sim.objects``.

Usage::

    uv run python tools/import_ycb.py
    uv run python tools/import_ycb.py --add apple=013_apple mug=025_mug
"""

from __future__ import annotations

import argparse
import concurrent.futures
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HF_BASE = "https://huggingface.co/datasets/ll4ma-lab/ycb-fixed-meshes/resolve/main"

DEFAULT_YCB_OBJECTS: tuple[tuple[str, str], ...] = (
    # Food / kitchen
    ("lemon", "014_lemon"),
    ("strawberry", "012_strawberry"),
    ("plum", "018_plum"),
    ("peach", "015_peach"),
    ("pear", "016_pear"),
    # Tools / hardware / household
    ("marker", "040_large_marker"),
    ("padlock", "038_padlock"),
    ("clamp", "050_medium_clamp"),
    ("foam_brick", "061_foam_brick"),
    ("sponge", "026_sponge"),
)

# Optional uniform scale factor so every object has a comfortable <= 5.2 cm grasp width.
_SCALE: dict[str, float] = {
    "lemon": 0.85,
    "plum": 0.90,
    "peach": 0.85,
    "pear": 0.80,
    "padlock": 0.76,
    "clamp": 0.55,
    "sponge": 0.65,
}


def _fetch_bytes(url: str) -> bytes:
    last_err: Exception | None = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "robot-agent-ycb-importer/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    assert last_err is not None
    raise last_err


def _parse_obj_vertices_and_faces(text: str) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            parts = line.split()[1:]
            idx = [int(p.split("/")[0]) - 1 for p in parts]
            for k in range(1, len(idx) - 1):
                tris.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), tris


def _mesh_volume(verts: np.ndarray, tris: list[tuple[int, int, int]]) -> float:
    if len(verts) == 0 or not tris:
        return 0.0
    tri_arr = np.asarray(tris, dtype=np.int64)
    v0 = verts[tri_arr[:, 0]]
    v1 = verts[tri_arr[:, 1]]
    v2 = verts[tri_arr[:, 2]]
    signed = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    return float(abs(np.sum(signed)))


def _transform_obj(text: str, offset: np.ndarray, scale: float = 1.0) -> str:
    dx, dy, dz = float(offset[0]), float(offset[1]), float(offset[2])
    out_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("v "):
            parts = line.split()
            x = (float(parts[1]) - dx) * scale
            y = (float(parts[2]) - dy) * scale
            z = (float(parts[3]) - dz) * scale
            out_lines.append(f"v {x:.8f} {y:.8f} {z:.8f}")
        elif line.startswith(("mtllib ", "usemtl ")):
            continue
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def _collision_obj_only(text: str) -> str:
    """Keep only vertices and vertex-index faces for a lightweight collision mesh."""
    out_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("v "):
            out_lines.append(line)
        elif line.startswith("f "):
            parts = [p.split("/")[0] for p in line.split()[1:]]
            out_lines.append("f " + " ".join(parts))
    return "\n".join(out_lines) + "\n"


def _fetch_ycb_mesh_and_texture(ycb_name: str) -> tuple[str, bytes, str]:
    """Fetch textured OBJ and PNG from Hugging Face YCB mirror (google_16k, fallback tsdf)."""
    variants = (
        ("google_16k", "textured.obj", "texture_map.png"),
        ("tsdf", "textured.obj", "textured.png"),
    )
    last_err: Exception | None = None
    for subdir, obj_fn, tex_fn in variants:
        try:
            obj_bytes = _fetch_bytes(f"{HF_BASE}/{ycb_name}/{subdir}/{obj_fn}")
            tex_bytes = _fetch_bytes(f"{HF_BASE}/{ycb_name}/{subdir}/{tex_fn}")
            return obj_bytes.decode("utf-8", errors="ignore"), tex_bytes, subdir
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    assert last_err is not None
    raise last_err


def import_one(
    our_name: str,
    ycb_name: str,
    out_root: Path,
    *,
    force: bool = False,
    scale: float | None = None,
) -> dict[str, Any]:
    """Download, centre, and write metadata for one YCB model."""
    out_dir = out_root / our_name
    meta_path = out_dir / "meta.yaml"
    if meta_path.exists() and not force:
        return yaml.safe_load(meta_path.read_text(encoding="utf-8"))

    obj_text, tex_bytes, subdir = _fetch_ycb_mesh_and_texture(ycb_name)

    verts, tris = _parse_obj_vertices_and_faces(obj_text)
    if len(verts) == 0:
        raise RuntimeError(f"Empty mesh for {ycb_name}")

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    s = _SCALE.get(our_name, 1.0) if scale is None else scale
    extents = (bmax - bmin) * s

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_col in out_dir.glob("model_collision_*.obj"):
        old_col.unlink()

    centered_obj = _transform_obj(obj_text, center, scale=s)
    (out_dir / "model.obj").write_text(centered_obj, encoding="utf-8")
    (out_dir / "texture.png").write_bytes(tex_bytes)
    (out_dir / "model_collision_0.obj").write_text(_collision_obj_only(centered_obj), encoding="utf-8")

    shifted_verts = (verts - center) * s
    vol = _mesh_volume(shifted_verts, tris)

    meta: dict[str, Any] = {
        "source_repo": f"ll4ma-lab/ycb-fixed-meshes ({subdir})",
        "source_model": ycb_name,
        "size": [round(float(extents[0]), 6), round(float(extents[1]), 6), round(float(extents[2]), 6)],
        "rest_height": round(float(extents[2]) / 2.0, 6),
        "visual_mesh": "model.obj",
        "texture": "texture.png",
        "collision_meshes": [{"file": "model_collision_0.obj", "volume": round(max(vol, 1e-9), 12)}],
    }
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Import official YCB scans into models/objects/.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/objects"),
        help="Destination directory (default: models/objects).",
    )
    parser.add_argument(
        "--add",
        nargs="+",
        default=None,
        help="Import specific pairs in name=ycb_id format (e.g. apple=013_apple mug=025_mug).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Optional uniform scale factor applied to imported objects.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing models.")
    args = parser.parse_args()

    pairs: list[tuple[str, str]]
    if args.add:
        pairs = []
        for spec in args.add:
            our_name, sep, ycb_name = spec.partition("=")
            if not sep:
                raise SystemExit(f"Expected name=ycb_id, got {spec!r}")
            pairs.append((our_name.strip(), ycb_name.strip()))
    else:
        pairs = list(DEFAULT_YCB_OBJECTS)

    def _run(pair: tuple[str, str]) -> tuple[str, str, dict[str, Any]]:
        our_name, ycb_name = pair
        meta = import_one(our_name, ycb_name, args.out, force=args.force, scale=args.scale)
        return our_name, ycb_name, meta

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for our_name, ycb_name, meta in pool.map(_run, pairs):
            sx, sy, sz = meta["size"]
            print(
                f"Imported {our_name:14s} ({ycb_name}): "
                f"size=({sx*100:.2f}, {sy*100:.2f}, {sz*100:.2f}) cm",
                flush=True,
            )


if __name__ == "__main__":
    main()
