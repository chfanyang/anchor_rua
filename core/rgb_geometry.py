"""Pinhole geometry and stereo triangulation in OpenCV axes (+x right, +y down, +z forward)."""

from __future__ import annotations

import numpy as np

from .types import CameraFrame


class StereoFailure(ValueError):
    """Raised when multi-view triangulation fails reprojection or parallax checks."""


def project_3d_to_2d(pt_world: np.ndarray, cam: CameraFrame) -> tuple[float, float, float]:
    """Return (u, v, signed camera Z). Negative Z is never a visible pixel."""
    point = np.asarray(pt_world, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite 3D point")
    x, y, z = cam.projection @ np.append(point, 1)
    if abs(z) < 1e-10:
        raise ValueError("Point on camera plane")
    return float(x / z), float(y / z), float(z)


def _unit(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-10:
        raise ValueError("Expected a finite, nonzero 3-vector")
    return v / np.linalg.norm(v)


def triangulate_points(
    views: list[tuple[CameraFrame, tuple[float, float]]],
) -> tuple[np.ndarray, float]:
    """Linear DLT followed by Gauss-Newton minimization of pixel residuals."""
    if len(views) < 2:
        raise ValueError("At least two observations required")
    pixels = np.asarray([uv for _, uv in views], dtype=float)
    if pixels.shape != (len(views), 2) or not np.isfinite(pixels).all():
        raise ValueError("Invalid pixel coordinates")
    P = np.stack([cam.projection for cam, _ in views])
    centers = np.stack([cam.T_world_from_cam_cv[:3, 3] for cam, _ in views])
    if np.max(np.linalg.norm(centers - centers[0], axis=1)) < 1e-6:
        raise ValueError("No stereo baseline")
    A = P[:, :2] - pixels[:, :, None] * P[:, 2:3]
    _, s, vt = np.linalg.svd(A.reshape(-1, 4), full_matrices=False)
    if s[-2] < s[0] * 1e-10 or abs(vt[-1, 3]) < 1e-10:
        raise ValueError("Degenerate triangulation")
    point = vt[-1, :3] / vt[-1, 3]

    def residual_and_jacobian(x):
        h = P @ np.append(x, 1)
        z = h[:, 2:]
        if np.any(z <= 1e-8):
            raise ValueError("Triangulated point behind a camera")
        uv = h[:, :2] / z
        J = (P[:, :2, :3] - uv[:, :, None] * P[:, 2:3, :3]) / z[:, :, None]
        return uv - pixels, J.reshape(-1, 3)

    residual, J = residual_and_jacobian(point)
    for _ in range(10):
        delta, _, rank, _ = np.linalg.lstsq(J, -residual.ravel(), rcond=1e-10)
        if rank < 3:
            raise ValueError("Insufficient parallax")
        if np.linalg.norm(delta) < 1e-10:
            break
        new_residual, new_J = residual_and_jacobian(point + delta)
        if np.linalg.norm(new_residual) >= np.linalg.norm(residual):
            break
        point, residual, J = point + delta, new_residual, new_J
    error = float(np.linalg.norm(residual, axis=1).mean())
    if not np.isfinite(error) or error > 6.0:
        raise StereoFailure(f"Mean reprojection error {error:.3f} px exceeds 6 px")
    return point, error


def ray_table_intersection(
    u: float, v: float, cam: CameraFrame, table_plane: tuple[np.ndarray, float]
) -> np.ndarray:
    """Intersect a forward camera ray with n @ x + d = 0."""
    n, d = table_plane
    T = cam.T_world_from_cam_cv
    ray = T[:3, :3] @ np.linalg.solve(cam.K, [u, v, 1.0])
    origin = T[:3, 3]
    denom = n @ ray
    if abs(denom) < 1e-10:
        raise ValueError("Ray parallel to table")
    t = -(n @ origin + d) / denom
    if not np.isfinite(t) or t <= 0:
        raise ValueError("No forward table intersection")
    return origin + t * ray


def build_local_frame(
    p1: np.ndarray,
    p2: np.ndarray,
    table_normal=(0.0, 0.0, 1.0),
    fallback_axis=(1.0, 0.0, 0.0),
    *,
    p3: np.ndarray | None = None,
) -> np.ndarray:
    """Build T_world_from_part. An off-axis p3 replaces the table reference."""
    p1 = np.asarray(p1, dtype=float)
    u = _unit(np.asarray(p2) - p1)
    ref = _unit(table_normal if p3 is None else np.asarray(p3) - p1)
    if abs(u @ ref) > 0.95:
        w = ref
        axis = _unit(fallback_axis)
        u = _unit(axis - (w @ axis) * w)
        v = np.cross(w, u)
    else:
        v = _unit(np.cross(ref, u))
        w = np.cross(u, v)
    T = np.eye(4)
    T[:3] = np.column_stack((u, v, w, p1))
    return T


def triangulate_checked(views, min_angle_deg=10.0):
    """A visible correspondence must have signal and useful parallax."""
    for cam, (u, v) in views:
        h, w = cam.rgb.shape[:2]
        if not (5 <= u < w - 5 and 5 <= v < h - 5):
            raise ValueError(f"Anchor clipped in {cam.name}")
        region = cam.rgb[round(v) - 5 : round(v) + 6, round(u) - 5 : round(u) + 6]
        if region.max() == 0:
            raise ValueError(f"Empty RGB region in {cam.name}")
    point, err = triangulate_points(views)
    a, b = (_unit(point - cam.T_world_from_cam_cv[:3, 3]) for cam, _ in views)
    angle = float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
    if min(angle, 180.0 - angle) < min_angle_deg:
        raise StereoFailure(f"Poor parallax {angle:.2f} degrees")
    return point, err, angle
