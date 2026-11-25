"""Episode record and JSONL serialization."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robot_agent.sim.objects import PlacedItem


@dataclass(frozen=True)
class Episode:
    """Complete specification of one reproducible task episode."""

    task: str
    seed: int
    instruction: str
    items: list[PlacedItem]
    targets: list[str] | dict[str, str]
    time_limit_s: float

    def to_dict(self) -> dict[str, Any]:
        """Convert this episode to a JSON-serializable dictionary."""
        return {
            "task": self.task,
            "seed": self.seed,
            "instruction": self.instruction,
            "items": [
                {"name": item.name, "pos": [item.pos[0], item.pos[1]], "yaw": item.yaw}
                for item in self.items
            ],
            "targets": self.targets,
            "time_limit_s": self.time_limit_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Episode:
        """Reconstruct an Episode from a parsed JSON dictionary."""
        items = [
            PlacedItem(
                name=str(entry["name"]),
                pos=(float(entry["pos"][0]), float(entry["pos"][1])),
                yaw=float(entry["yaw"]),
            )
            for entry in data["items"]
        ]
        raw_targets = data["targets"]
        targets: list[str] | dict[str, str]
        if isinstance(raw_targets, list):
            targets = [str(t) for t in raw_targets]
        elif isinstance(raw_targets, dict):
            targets = {str(k): str(v) for k, v in raw_targets.items()}
        else:
            raise TypeError(f"Unsupported targets type: {type(raw_targets).__name__}")
        return cls(
            task=str(data["task"]),
            seed=int(data["seed"]),
            instruction=str(data["instruction"]),
            items=items,
            targets=targets,
            time_limit_s=float(data["time_limit_s"]),
        )


def write_jsonl(path: str | Path, episodes: Sequence[Episode]) -> None:
    """Write episodes to a JSONL file, one episode per line."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for episode in episodes:
            fh.write(json.dumps(episode.to_dict(), sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[Episode]:
    """Read episodes from a JSONL file written by ``write_jsonl``."""
    in_path = Path(path)
    episodes: list[Episode] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            episodes.append(Episode.from_dict(json.loads(stripped)))
    return episodes
