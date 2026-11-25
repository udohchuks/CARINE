"""Protocol for any leader that drives the SO-101 follower arm."""

from __future__ import annotations

from typing import Protocol


class Leader(Protocol):
    """Produces target joint actions in LeRobot units for each control tick.

    Future implementations will include a privileged simulator teacher and the
    physical SO-101 leader arm.
    """

    def reset(self) -> None:
        """Reset any internal leader state at the start of an episode."""
        ...

    def get_action(self, t: float) -> dict[str, float]:
        """Return target joint positions in LeRobot units at time ``t`` (seconds)."""
        ...
