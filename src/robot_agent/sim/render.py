"""Renderer interface and MuJoCo classic renderer backend.

On headless Linux machines (such as cloud GPUs with no display), set the
environment variable ``MUJOCO_GL=egl`` before importing MuJoCo so offscreen
rendering uses EGL instead of a windowing system.
"""

from __future__ import annotations

from typing import Protocol

import mujoco
import numpy as np

from robot_agent.sim.config import SceneConfig


class Renderer(Protocol):
    """Minimal camera renderer interface returning HxWx3 uint8 RGB images."""

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        """Render an RGB image (H, W, 3) of dtype uint8 for the named camera."""
        ...


class ClassicRenderer:
    """Offscreen renderer built on MuJoCo's classic OpenGL renderer.

    Shares one ``mujoco.Renderer`` instance per distinct ``(width, height)`` size.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        sizes: dict[str, tuple[int, int]],
        camera_map: dict[str, str] | None = None,
    ) -> None:
        self._sizes = dict(sizes)
        self._camera_map = (
            dict(camera_map) if camera_map is not None else {name: name for name in sizes}
        )
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        for width, height in set(self._sizes.values()):
            self._renderers[(width, height)] = mujoco.Renderer(
                model, height=height, width=width
            )

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        """Render the named camera to an (H, W, 3) uint8 RGB array."""
        if camera not in self._sizes:
            raise KeyError(f"Unknown camera {camera!r}; configured: {sorted(self._sizes)}")
        size = self._sizes[camera]
        mj_camera = self._camera_map.get(camera, camera)
        renderer = self._renderers[size]
        renderer.update_scene(data, camera=mj_camera)
        return renderer.render().copy()

    def close(self) -> None:
        """Release underlying MuJoCo OpenGL renderers."""
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()


def make_renderer(cfg: SceneConfig, model: mujoco.MjModel) -> Renderer:
    """Create the renderer selected by ``cfg.renderer``."""
    if cfg.renderer == "classic":
        sizes = {name: cam.size for name, cam in cfg.cameras.items()}
        camera_map = {name: (cam.name_in_model or name) for name, cam in cfg.cameras.items()}
        return ClassicRenderer(model, sizes=sizes, camera_map=camera_map)
    raise NotImplementedError(f"renderer '{cfg.renderer}' is planned for step 0a.2")
