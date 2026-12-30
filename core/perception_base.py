"""Abstract perception contract between perception providers and primitive execution."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from .types import Scene3D


class PerceptionProvider(ABC):
    """Single handshake interface returning camera-visible 3D scene snapshots."""

    @abstractmethod
    def perceive_scene(
        self, target_categories: Sequence[str] | None = None
    ) -> Scene3D:
        """Capture one open-loop snapshot of camera-visible outer surface clouds."""
