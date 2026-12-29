"""All poses map local column vectors to world coordinates, in metres."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

Arm = Literal["left", "right"]
ARMS: tuple[Arm, ...] = ("left", "right")


def checked_pose(value: np.ndarray) -> np.ndarray:
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Expected a finite homogeneous 4x4 transform")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0:
        raise ValueError("Pose rotation must be right-handed and orthonormal")
    return T


@dataclass(frozen=True)
class CameraFrame:
    name: str
    rgb: np.ndarray
    K: np.ndarray
    T_world_from_cam_cv: np.ndarray

    def __post_init__(self):
        if (
            self.rgb.ndim != 3
            or self.rgb.shape[2] != 3
            or self.rgb.dtype != np.uint8
            or not self.rgb.size
        ):
            raise ValueError("Expected a nonempty H x W x 3 uint8 RGB image")
        if (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.allclose(self.K[2], [0, 0, 1])
        ):
            raise ValueError("Invalid pinhole intrinsics")
        checked_pose(self.T_world_from_cam_cv)

    @property
    def projection(self) -> np.ndarray:
        T = self.T_world_from_cam_cv
        R = T[:3, :3].T
        return self.K @ np.column_stack((R, -R @ T[:3, 3]))


@dataclass(frozen=True)
class PartScale:
    L: float
    W: float
    h_bottom: float
    h_top: float

    @property
    def H(self):
        return self.h_bottom + self.h_top


@dataclass(frozen=True)
class PartFrame:
    obj: str
    part: str
    T: np.ndarray
    scale: PartScale
    anchors: np.ndarray
    reprojection_px: tuple[float, ...]
    angles_deg: tuple[float, ...]


@dataclass(frozen=True)
class MotionSpec:
    kind: Literal["translate", "rotate"]
    axis: Literal["u", "v", "w"]
    amount: float

    def __post_init__(self):
        if (
            self.kind not in ("translate", "rotate")
            or self.axis not in ("u", "v", "w")
            or not np.isfinite(self.amount)
        ):
            raise ValueError("Invalid local motion")


def translate(axis, dist_m):
    return MotionSpec("translate", axis, dist_m)


def rotate(axis, angle_rad):
    return MotionSpec("rotate", axis, angle_rad)


@dataclass(frozen=True)
class CylinderObstacle:
    center_xy: np.ndarray
    radius_m: float
    z_min: float
    z_max: float
    name: str = ""


@dataclass(frozen=True)
class ReprojReport:
    in_view: bool
    overlap_count: int
    min_dist_px: float
    projected_uvs: np.ndarray
    ok: bool


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    error: str | None = None
