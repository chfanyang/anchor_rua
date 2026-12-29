from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

from ..core.types import Arm, CameraFrame


class BaseEnvAdapter(ABC):
    @abstractmethod
    def reset(self, task_name: str, seed: int = 0) -> None: ...

    @abstractmethod
    def get_rgb_observations(self) -> dict[str, CameraFrame]: ...

    @abstractmethod
    def get_ee_pose(self, arm: Arm) -> np.ndarray:
        """Return T_world_from_tcp in metres."""

    @abstractmethod
    def move_ee_pose(
        self, arm: Arm, T_world_from_ee: np.ndarray, compliant: bool = False, max_steps: int = 60
    ) -> dict: ...

    @abstractmethod
    def set_gripper(self, arm: Arm, width_m: float) -> dict: ...

    @abstractmethod
    def return_home(self, arm: Literal["left", "right", "both"] = "both") -> dict:
        """Restore reset arm joints without releasing a payload."""

    @abstractmethod
    def capture_multi_view(
        self,
        arm: Arm,
        look_at_3d: np.ndarray | None = None,
        *,
        target_uv: tuple[float, float] | None = None,
        table_z: float = 0.74,
    ) -> list[CameraFrame]:
        """Capture calibrated RGB views, optionally aiming from a head-camera pixel."""
