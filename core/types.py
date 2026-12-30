"""Core geometry and perception-manipulation handshake types. All units in metres."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Arm = Literal["left", "right"]
ARMS: tuple[Arm, ...] = ("left", "right")
SymmetryKind = Literal["none", "flip_180", "axial_w"]


def checked_pose(value: np.ndarray) -> np.ndarray:
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Expected a finite homogeneous 4x4 transform")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0:
        raise ValueError("Pose rotation must be right-handed and orthonormal")
    return T


def _checked_points(pts: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be a finite (N, 3) array, got shape {arr.shape}")
    return arr


@dataclass(frozen=True)
class Object3D:
    """Camera-visible outer surface points of one detected scene instance."""

    category: str
    instance_id: int
    points_xyz: np.ndarray
    parts: dict[str, np.ndarray] = field(default_factory=dict)
    is_target: bool = False

    def __post_init__(self):
        if not isinstance(self.category, str) or not self.category:
            raise ValueError("Object3D.category must be a nonempty string")
        if not isinstance(self.instance_id, int) or isinstance(self.instance_id, bool) or self.instance_id < 0:
            raise ValueError("Object3D.instance_id must be a non-negative integer")
        pts = _checked_points(self.points_xyz, "points_xyz")
        object.__setattr__(self, "points_xyz", pts)
        clean_parts: dict[str, np.ndarray] = {}
        for key, val in self.parts.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Part key must be a nonempty string")
            clean_parts[key] = _checked_points(val, f"parts[{key!r}]")
        object.__setattr__(self, "parts", clean_parts)


@dataclass(frozen=True)
class Scene3D:
    """Single open-loop perception snapshot of camera-visible 3D surfaces."""

    objects: list[Object3D]
    table_z: float

    def __post_init__(self):
        if not np.isfinite(self.table_z):
            raise ValueError("Scene3D.table_z must be finite")
        object.__setattr__(self, "table_z", float(self.table_z))

    def by_category(self, category: str, *, targets_only: bool = False) -> list[Object3D]:
        return [
            obj
            for obj in self.objects
            if obj.category == category and (not targets_only or obj.is_target)
        ]

    def first(self, category: str, *, targets_only: bool = False) -> Object3D:
        matches = self.by_category(category, targets_only=targets_only)
        if not matches:
            raise KeyError(f"No Object3D found for category {category!r}")
        return matches[0]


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
    """Canonical local part frame: +w unobstructed approach/exit, v pinch/tilt axis, u = v x w."""

    obj: str
    part: str
    T: np.ndarray
    scale: PartScale | tuple[float, float, float]
    anchors: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=float))
    reprojection_px: tuple[float, ...] = ()
    angles_deg: tuple[float, ...] = ()
    symmetry: SymmetryKind = "none"
    z_top: float | None = None
    valid: bool = True
    instance_id: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "T", checked_pose(self.T))
        if self.symmetry not in ("none", "flip_180", "axial_w"):
            raise ValueError(f"Invalid symmetry {self.symmetry!r}")
        if not isinstance(self.scale, PartScale):
            s = tuple(float(x) for x in self.scale)
            if len(s) != 3 or not all(np.isfinite(x) and x >= 0.0 for x in s):
                raise ValueError(f"Expected 3 non-negative finite scales, got {self.scale}")
            object.__setattr__(self, "scale", s)

    @property
    def pos(self) -> np.ndarray:
        return self.T[:3, 3]

    @property
    def length(self) -> float:
        return float(self.scale.L) if isinstance(self.scale, PartScale) else float(self.scale[0])

    @property
    def width(self) -> float:
        return float(self.scale.W) if isinstance(self.scale, PartScale) else float(self.scale[1])

    @property
    def height(self) -> float:
        return float(self.scale.H) if isinstance(self.scale, PartScale) else float(self.scale[2])

    @property
    def top_z(self) -> float:
        if self.z_top is not None:
            return float(self.z_top)
        if isinstance(self.scale, PartScale):
            return float(self.T[2, 3] + self.scale.h_top)
        return float(self.T[2, 3] + 0.5 * self.scale[2])

    @property
    def h_top(self) -> float:
        if isinstance(self.scale, PartScale):
            return float(self.scale.h_top)
        return max(0.0, self.top_z - float(self.T[2, 3]))

    @classmethod
    def from_geometry(
        cls,
        T: np.ndarray,
        *,
        symmetry: SymmetryKind = "none",
        scale: tuple[float, float, float] = (0.0, 0.0, 0.0),
        z_top: float | None = None,
        valid: bool = True,
        obj: str = "",
        part: str = "",
        instance_id: int | None = None,
    ) -> "PartFrame":
        return cls(
            obj=obj,
            part=part,
            T=T,
            scale=scale,
            symmetry=symmetry,
            z_top=z_top,
            valid=valid,
            instance_id=instance_id,
        )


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
class ObstacleCylinder:
    center_xy: np.ndarray
    radius: float
    z_top: float
    no_fly: bool = False
    name: str = ""
    z_min: float = 0.0

    def __post_init__(self):
        xy = np.asarray(self.center_xy, dtype=np.float64).reshape(2)
        if not np.isfinite(xy).all() or self.radius < 0 or not np.isfinite(self.z_top):
            raise ValueError("Invalid ObstacleCylinder")
        object.__setattr__(self, "center_xy", xy)
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(self, "z_top", float(self.z_top))
        object.__setattr__(self, "z_min", float(self.z_min))


ObstacleFootprint = ObstacleCylinder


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
