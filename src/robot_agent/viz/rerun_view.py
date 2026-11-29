"""Live Rerun web streaming and optional .rrd recording for headless episodes."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np


def rerun_available() -> bool:
    """Return True if the optional ``rerun-sdk`` package is installed."""
    return importlib.util.find_spec("rerun") is not None


class RerunStream:
    """Streams cameras, joint positions/commands, score, and phase to Rerun.

    Never logs privileged object poses. Writes no files unless ``save_path`` is set.
    """

    def __init__(
        self,
        app_id: str,
        *,
        serve_web: bool = False,
        web_port: int = 9090,
        grpc_port: int = 9876,
        save_path: Path | None = None,
        memory_limit: str = "2GB",
    ) -> None:
        import rerun as rr

        self._rr = rr
        self._web_url: str | None = None
        self._instruction_logged = False

        self._rec = rr.RecordingStream(app_id)
        rr.set_global_data_recording(self._rec)

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)

        if serve_web:
            cors_origins = self._cors_origins(web_port)
            if save_path is not None:
                # Tee into both the gRPC server sink and a local .rrd file without dropping either.
                server_sink = rr.GrpcServerSink(
                    port=grpc_port,
                    server_memory_limit=memory_limit,
                    cors_allow_origin=cors_origins,
                )
                rr.set_sinks(server_sink, rr.FileSink(str(save_path)), recording=self._rec)
                grpc_uri = f"rerun+http://127.0.0.1:{grpc_port}/proxy"
            else:
                grpc_uri = rr.serve_grpc(
                    grpc_port=grpc_port,
                    server_memory_limit=memory_limit,
                    cors_allow_origin=cors_origins,
                    recording=self._rec,
                )
            rr.serve_web_viewer(web_port=web_port, open_browser=False)
            self._web_url = self._build_viewer_url(web_port, grpc_port, grpc_uri)
        elif save_path is not None:
            rr.save(str(save_path), recording=self._rec)

    @staticmethod
    def _cors_origins(web_port: int) -> list[str]:
        """Return allowed CORS origins for RunPod's cross-port HTTPS proxy."""
        pod_id = os.environ.get("RUNPOD_POD_ID")
        if pod_id:
            return [f"https://{pod_id}-{web_port}.proxy.runpod.net"]
        return []

    @staticmethod
    def _build_viewer_url(web_port: int, grpc_port: int, local_grpc_uri: str) -> str:
        pod_id = os.environ.get("RUNPOD_POD_ID")
        if pod_id:
            remote_grpc = f"rerun+https://{pod_id}-{grpc_port}.proxy.runpod.net/proxy"
            return f"https://{pod_id}-{web_port}.proxy.runpod.net/?url={quote(remote_grpc, safe='')}"
        return f"http://localhost:{web_port}/?url={quote(local_grpc_uri, safe='')}"

    @property
    def web_url(self) -> str | None:
        """URL to open in Chrome when ``serve_web=True``, else None."""
        return self._web_url

    def log_step(
        self,
        *,
        t: float,
        obs: dict[str, Any],
        action: dict[str, float],
        score_text: str,
        phase_text: str,
        instruction: str,
        projected_3d: np.ndarray | None = None,
    ) -> None:
        """Log one control tick of cameras, joints, commands, score, and phase."""
        rr = self._rr
        rr.set_time("sim_time", duration=t, recording=self._rec)

        if not self._instruction_logged:
            rr.log("status/instruction", rr.TextDocument(instruction), recording=self._rec)
            self._instruction_logged = True

        for key, value in obs.items():
            if isinstance(value, np.ndarray) and value.ndim == 3:
                rr.log(f"cameras/{key}", rr.Image(value), recording=self._rec)
            elif key.endswith(".pos") and isinstance(value, (int, float)):
                joint = key.removesuffix(".pos")
                rr.log(f"joints/actual/{joint}", rr.Scalars(float(value)), recording=self._rec)

        for key, value in action.items():
            if key.endswith(".pos"):
                joint = key.removesuffix(".pos")
                rr.log(f"joints/command/{joint}", rr.Scalars(float(value)), recording=self._rec)

        if projected_3d is not None and len(projected_3d) > 0:
            pts = np.asarray(projected_3d, dtype=np.float32).reshape(-1, 3)
            rr.log(
                "world/projected_chunk/path",
                rr.LineStrips3D([pts], colors=[[0, 229, 255]]),
                recording=self._rec,
            )
            rr.log(
                "world/projected_chunk/points",
                rr.Points3D(pts, radii=0.004, colors=[[255, 179, 0]]),
                recording=self._rec,
            )

        rr.log("status/score", rr.TextDocument(score_text), recording=self._rec)
        rr.log("status/phase", rr.TextDocument(phase_text), recording=self._rec)

    def close(self) -> None:
        """Flush buffered messages and close the Rerun recording cleanly."""
        self._rec.flush()
        self._rr.disconnect(recording=self._rec)
