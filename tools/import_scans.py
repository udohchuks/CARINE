"""Import Google Scanned Objects from kevinzakka/mujoco_scanned_objects.

Downloads the visual mesh, texture, and convex collision hulls for each
configured scan, shifts all vertices so the collision bounding-box centre sits
at the origin, computes each hull's volume for mass distribution, and writes
``meta.yaml`` alongside the assets.

Usage::

    uv run python tools/import_scans.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = "kevinzakka/mujoco_scanned_objects"
COMMIT = "6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/models"

DEFAULT_OBJECTS: tuple[tuple[str, str], ...] = (
    ("police_car", "CITY_TAXI_POLICE_CAR"),
    ("school_bus", "SCHOOL_BUS"),
    ("robot_chrome", "Android_Figure_Chrome"),
    ("robot_orange", "Android_Figure_Orange"),
    ("robot_panda", "Android_Figure_Panda"),
    ("toy_dog", "Toysmith_Windem_Up_Flippin_Animals_Dog"),
    ("bull", "Schleich_Hereford_Bull"),
    ("lion", "Schleich_Lion_Action_Figure"),
    ("ladybug", "LADYBUG_BEAD"),
)

# Models that contain two side-by-side items in upstream GSO: keep only the
# requested half ('neg_y' keeps the police car from CITY_TAXI_POLICE_CAR) and
# align its horizontal principal axis so the bounding box matches the body.
_SPLIT_HALF: dict[str, str] = {
    "police_car": "neg_y",
}

# Optional uniform scale factor so large figurines match the tabletop/box scale.
_SCALE: dict[str, float] = {
    "bull": 0.78,
}

_COLLISION_RE = re.compile(r'file="(model_collision_\d+\.obj)"')


def _fetch_bytes(url: str) -> bytes:
    last_err: Exception | None = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "robot-agent-scan-importer/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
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
    arr = np.asarray(verts, dtype=np.float64)
    return arr, tris


def _mesh_volume(verts: np.ndarray, tris: list[tuple[int, int, int]]) -> float:
    if len(verts) == 0 or not tris:
        return 0.0
    tri_arr = np.asarray(tris, dtype=np.int64)
    v0 = verts[tri_arr[:, 0]]
    v1 = verts[tri_arr[:, 1]]
    v2 = verts[tri_arr[:, 2]]
    signed = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    return float(abs(np.sum(signed)))


def _transform_obj_vertices(
    text: str,
    offset: np.ndarray,
    rot_xy: np.ndarray | None = None,
    keep_vert_mask: np.ndarray | None = None,
    scale: float = 1.0,
) -> str:
    """Translate (and optionally rotate in XY / scale / filter faces) vertices in an OBJ string."""
    out_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("v "):
            parts = line.split()
            p = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            p = p - offset
            if rot_xy is not None:
                p[:2] = rot_xy @ p[:2]
            if scale != 1.0:
                p = p * scale
            out_lines.append(f"v {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}")
        elif keep_vert_mask is not None and line.startswith("f "):
            parts = line.split()[1:]
            idx = [int(p.split("/")[0]) - 1 for p in parts]
            if all(keep_vert_mask[i] for i in idx):
                out_lines.append(line)
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def _pca_xy_rotation(verts: np.ndarray) -> np.ndarray:
    """Return a 2x2 rotation matrix aligning the horizontal principal axis with +X."""
    xy = verts[:, :2] - verts[:, :2].mean(axis=0)
    cov = np.cov(xy.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    angle = float(np.arctan2(major[1], major[0]))
    c, s = float(np.cos(-angle)), float(np.sin(-angle))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def import_one(our_name: str, gso_name: str, out_root: Path, *, force: bool = False) -> dict[str, Any]:
    """Download, centre, and write metadata for one GSO model."""
    out_dir = out_root / our_name
    meta_path = out_dir / "meta.yaml"
    if meta_path.exists() and not force:
        return yaml.safe_load(meta_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"{RAW_BASE}/{gso_name}"

    model_xml = _fetch_bytes(f"{base_url}/model.xml").decode("utf-8")
    col_files = sorted(
        set(_COLLISION_RE.findall(model_xml)),
        key=lambda fn: int(fn.split("_")[-1].split(".")[0]),
    )
    if not col_files:
        raise RuntimeError(f"No collision meshes found in {gso_name}/model.xml")

    files_to_fetch = ["model.obj", "texture.png", *col_files]
    fetched: dict[str, bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        fut_map = {
            pool.submit(_fetch_bytes, f"{base_url}/{fname}"): fname for fname in files_to_fetch
        }
        for fut in concurrent.futures.as_completed(fut_map):
            fname = fut_map[fut]
            fetched[fname] = fut.result()

    col_texts: dict[str, str] = {}
    col_tris: dict[str, list[tuple[int, int, int]]] = {}
    col_verts_by_file: dict[str, np.ndarray] = {}
    for fname in col_files:
        txt = fetched[fname].decode("utf-8")
        col_texts[fname] = txt
        verts, tris = _parse_obj_vertices_and_faces(txt)
        col_verts_by_file[fname] = verts
        col_tris[fname] = tris

    vis_text = fetched["model.obj"].decode("utf-8")
    vis_verts, _ = _parse_obj_vertices_and_faces(vis_text)

    split_mode = _SPLIT_HALF.get(our_name)
    rot_xy: np.ndarray | None = None
    vis_keep_mask: np.ndarray | None = None

    if split_mode == "neg_y":
        all_raw = np.vstack([v for v in col_verts_by_file.values() if len(v) > 0])
        mid_y = float(0.5 * (all_raw[:, 1].min() + all_raw[:, 1].max()))
        col_files = [
            f for f in col_files if len(col_verts_by_file[f]) > 0 and float(col_verts_by_file[f][:, 1].mean()) < mid_y
        ]
        vis_keep_mask = vis_verts[:, 1] < mid_y
        kept_col = np.vstack([col_verts_by_file[f] for f in col_files])
        rot_xy = _pca_xy_rotation(kept_col)
    else:
        kept_col = np.vstack([col_verts_by_file[f] for f in col_files if len(col_verts_by_file[f]) > 0])

    # Compute overall bounding box (in post-rotation frame) from collision hulls.
    if rot_xy is not None:
        raw_mean = kept_col.mean(axis=0)
        rot_col = kept_col - raw_mean
        rot_col[:, :2] = (rot_xy @ rot_col[:, :2].T).T
        bmin = rot_col.min(axis=0)
        bmax = rot_col.max(axis=0)
        rot_center = 0.5 * (bmin + bmax)
        # Convert rot_center back into pre-rotation offset so (p - offset) rotated is centered at 0.
        inv_xy = rot_xy.T @ rot_center[:2]
        offset = raw_mean + np.array([inv_xy[0], inv_xy[1], rot_center[2]], dtype=np.float64)
        extents = bmax - bmin
    else:
        bmin = kept_col.min(axis=0)
        bmax = kept_col.max(axis=0)
        offset = 0.5 * (bmin + bmax)
        extents = bmax - bmin

    scale = _SCALE.get(our_name, 1.0)
    extents = extents * scale

    # Clean out any stale collision OBJ files when overwriting.
    for old_col in out_dir.glob("model_collision_*.obj"):
        old_col.unlink()

    (out_dir / "texture.png").write_bytes(fetched["texture.png"])
    (out_dir / "model.obj").write_text(
        _transform_obj_vertices(
            vis_text, offset, rot_xy=rot_xy, keep_vert_mask=vis_keep_mask, scale=scale
        ),
        encoding="utf-8",
    )

    collision_meta: list[dict[str, Any]] = []
    for fname in col_files:
        shifted_txt = _transform_obj_vertices(col_texts[fname], offset, rot_xy=rot_xy, scale=scale)
        (out_dir / fname).write_text(shifted_txt, encoding="utf-8")
        shifted_verts = col_verts_by_file[fname] - offset
        if rot_xy is not None:
            shifted_verts[:, :2] = (rot_xy @ shifted_verts[:, :2].T).T
        if scale != 1.0:
            shifted_verts = shifted_verts * scale
        vol = _mesh_volume(shifted_verts, col_tris[fname])
        collision_meta.append({"file": fname, "volume": round(vol, 12)})

    meta: dict[str, Any] = {
        "source_repo": REPO,
        "source_commit": COMMIT,
        "source_model": gso_name,
        "size": [round(float(extents[0]), 6), round(float(extents[1]), 6), round(float(extents[2]), 6)],
        "rest_height": round(float(extents[2]) / 2.0, 6),
        "visual_mesh": "model.obj",
        "texture": "texture.png",
        "collision_meshes": collision_meta,
    }
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Import GSO scans into models/objects/.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/objects"),
        help="Destination directory (default: models/objects).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing models.",
    )
    args = parser.parse_args()

    for our_name, gso_name in DEFAULT_OBJECTS:
        print(f"Importing {our_name} ({gso_name})...", flush=True)
        meta = import_one(our_name, gso_name, args.out, force=args.force)
        sx, sy, sz = meta["size"]
        n_hulls = len(meta["collision_meshes"])
        print(
            f"  done: size=({sx*100:.2f}, {sy*100:.2f}, {sz*100:.2f}) cm, "
            f"rest_height={meta['rest_height']*100:.2f} cm, hulls={n_hulls}",
            flush=True,
        )


if __name__ == "__main__":
    main()
