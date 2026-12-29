"""Pinhole geometry in OpenCV axes (+x right, +y down, +z forward)."""

from dataclasses import dataclass

import cv2
import numpy as np

from .types import CameraFrame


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


def compute_visual_servo_delta(target_uv, current_uv, depth_m, cam, gain=0.7):
    du, dv = np.subtract(target_uv, current_uv)
    delta = cam.T_world_from_cam_cv[:3, :3] @ np.linalg.solve(cam.K, [du, dv, 0.0]) * depth_m * gain
    return delta * min(1.0, 0.02 / max(np.linalg.norm(delta), 1e-10))


def estimate_part_scale(p1, p2, cam, width_chord, table_z, top):
    """Manual mask chord and a triangulated top anchor for the upright object."""
    from .types import PartScale

    z = project_3d_to_2d(p1, cam)[2]
    a, b = np.asarray(width_chord, float)
    width = np.linalg.norm((a - b) / cam.K.diagonal()[:2]) * z
    if z <= 0 or width <= 0 or p1[2] < table_z:
        raise ValueError("Invalid physical scale")
    return PartScale(
        float(np.linalg.norm(p2 - p1)),
        float(width),
        float(p1[2] - table_z),
        max(0.0, float(top[2] - p1[2])),
    )


def sample_epipolar_segment(uv_view1, cam1, cam2, table_plane, z_range=(0.0, 0.4), num_samples=512):
    """Project the part of the first optical ray inside a metric table slab."""
    normal, d = table_plane
    n = _unit(normal)
    d = float(d) / np.linalg.norm(normal)
    T = cam1.T_world_from_cam_cv
    C = T[:3, 3]
    ray = T[:3, :3] @ np.linalg.solve(cam1.K, [*uv_view1, 1.0])
    low, high = z_range
    if high <= low or num_samples < 2 or abs(ray @ n) < 1e-9:
        raise ValueError("Invalid height range or grazing viewing ray")
    t = (np.linspace(low, high, num_samples) - d - C @ n) / (ray @ n)
    xyz = C + t[:, None] * ray
    uvz = np.c_[xyz, np.ones(len(t))] @ cam2.projection.T
    ok = (t > 0) & (uvz[:, 2] > 1e-6)
    uv = uvz[ok, :2] / uvz[ok, 2:]
    h, w = cam2.rgb.shape[:2]
    return [(float(x), float(y)) for x, y in uv if 0 <= x < w - 1 and 0 <= y < h - 1]


def mask_chord(mask, uv, direction=(1.0, 0.0), *, snap_px=2.0):
    """Contiguous silhouette chord through an interior (or near-boundary) anchor."""
    d = np.asarray(direction, float)
    if np.linalg.norm(d) < 1e-6:
        raise ValueError("Degenerate chord")
    d = d / np.linalg.norm(d)
    h, w = mask.shape
    center = np.asarray(uv, float)
    cx, cy = int(round(center[0])), int(round(center[1]))
    if not (0 <= cx < w and 0 <= cy < h and mask[cy, cx]):
        ys, xs = np.where(mask)
        if not len(xs):
            raise ValueError("Chord center outside mask")
        pts = np.column_stack((xs, ys)).astype(float)
        dists = np.linalg.norm(pts - center, axis=1)
        idx = int(dists.argmin())
        if dists[idx] > snap_px:
            raise ValueError("Chord center outside mask")
        center = pts[idx]
    t = np.arange(0, np.hypot(h, w) + 2, 0.25)
    endpoints = []
    for sign in (-1, 1):
        xy = center + sign * t[:, None] * d
        x, y = np.rint(xy).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & mask[y.clip(0, h - 1), x.clip(0, w - 1)]
        if not inside[0]:
            raise ValueError("Chord center outside mask")
        endpoints.append(xy[np.flatnonzero(~inside)[0] - 1])
    return np.asarray(endpoints)


class StereoFailure(ValueError):
    """A changed viewing angle may fix this observation."""


def survey_once_more(capture, process, uv, principal, log):
    """Permit one new viewpoint for geometric failures, never a new control trial."""
    uv = np.asarray(uv, float)
    for i in range(2):
        log.append({"aim_uv": uv.tolist()})
        try:
            views = capture(uv)
            return views, process(views, i)
        except (StereoFailure, RuntimeError) as exc:
            if not isinstance(exc, StereoFailure) and str(exc) != "Stale wrist RGB after survey":
                raise
            log[-1]["reason"] = str(exc)
            if i:
                raise
            toward = np.asarray(principal) - uv
            if np.linalg.norm(toward) < 1:
                toward = np.array([1.0, 0.0])
            shift = np.clip(0.65 * np.linalg.norm(toward), 0.09 * principal[0], 0.22 * principal[0])
            uv = uv + shift * toward / np.linalg.norm(toward)


def epipolar_band(views, primary, table_z, half_width=None):
    """Rasterize the projected centroid ray in the 0–35 cm table slab."""
    import cv2

    y, x = np.where(primary)
    if len(x) == 0:
        raise StereoFailure("Empty primary mask")
    line = sample_epipolar_segment(
        (x.mean(), y.mean()), *views, ([0, 0, 1], -table_z), z_range=(0, 0.35)
    )
    if not line:
        raise StereoFailure("Centroid ray outside second view")
    strip = np.zeros(views[1].rgb.shape[:2], np.uint8)
    half_width = half_width or max(3, round(0.13 * np.sqrt(len(x))))
    cv2.polylines(strip, [np.rint(line).astype(np.int32)], False, 1, 2 * half_width + 1)
    return strip.astype(bool), line


def rank_masks(candidates, confirmed=(), band=None):
    """Containment matters as well as IoU when a false proposal is a small subpart."""
    import cv2

    eligible = []
    rows = []
    for rank, candidate in enumerate(candidates, 1):
        raw = candidate["mask"].astype(np.uint8)
        if not raw.any():
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
        mask = labels == 1 + int(stats[1:, 4].argmax())
        max_iou = contained = 0.0
        for known in confirmed:
            inter = int((mask & known).sum())
            max_iou = max(max_iou, inter / int((mask | known).sum()))
            contained = max(contained, inter / min(int(mask.sum()), max(1, int(known.sum()))))
        hits = int((mask & band).sum()) if band is not None else int(mask.sum())
        valid = hits >= 3 and max_iou < 0.25 and contained < 0.55
        # SAM mask quality alone is not semantic confidence. Retain grounding
        # evidence and downrank clipped observations before geometric ranking.
        clipped = bool(mask[[0, -1], :].any() or mask[:, [0, -1]].any())
        grounding = candidate.get("grounding_score", 0.0)
        score = (
            candidate["score"]
            + 0.55 * grounding
            - 0.25 * clipped
            + 0.15 * min(1.0, hits / (0.15 * mask.sum()))
            - 0.5 * contained
        )
        rows.append(
            dict(
                rank=rank,
                grounding_score=grounding,
                clipped=clipped,
                score=candidate["score"],
                overlap_px=hits,
                max_iou=max_iou,
                containment=contained,
                eligible=valid,
            )
        )
        if valid:
            eligible.append((score, rank, dict(candidate, mask=mask)))
    return max(eligible, key=lambda item: item[0]) if eligible else None, rows


def ray_line_param(origin: np.ndarray, axis: np.ndarray, uv, cam: CameraFrame) -> float:
    """Closest parameter s along (origin + s * axis) to the camera ray through uv."""
    T = cam.T_world_from_cam_cv
    c = T[:3, 3]
    r = _unit(T[:3, :3] @ np.linalg.solve(cam.K, [float(uv[0]), float(uv[1]), 1.0]))
    a = _unit(axis)
    # Solve min_{s, t} || (origin + s * a) - (c + t * r) ||^2
    w0 = origin - c
    dot = float(a @ r)
    denom = 1.0 - dot * dot
    if denom < 1e-6:
        raise ValueError("Viewing ray nearly parallel to target axis")
    s = (dot * float(r @ w0) - float(a @ w0)) / denom
    t = (float(r @ w0) - dot * float(a @ w0)) / denom
    if t <= 0 or not np.isfinite(s):
        raise ValueError("Ray-line intersection behind camera")
    return float(s)


def _projected_axis_2d(origin: np.ndarray, axis: np.ndarray, cam: CameraFrame) -> np.ndarray | None:
    u0, v0, z0 = project_3d_to_2d(origin, cam)
    u1, v1, z1 = project_3d_to_2d(origin + 0.02 * _unit(axis), cam)
    if z0 <= 1e-6 or z1 <= 1e-6:
        return None
    vec = np.array([u1 - u0, v1 - v0], dtype=float)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-4 else None


def estimate_part_scale_rgb(
    T_part: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    views: list[CameraFrame],
    masks: list[np.ndarray],
    table_plane: tuple[np.ndarray, float],
):
    """Pure-RGB physical scale (L, W, h_bottom, h_top) from multi-view masks and local frame."""
    from .types import PartScale

    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n, d_plane = table_plane
    n_unit = _unit(n)
    d_norm = float(d_plane) / float(np.linalg.norm(n))

    L = float(np.linalg.norm(p2 - p1))
    v_axis = _unit(T_part[:3, 1])
    w_axis = _unit(T_part[:3, 2])

    # Width W: select view whose optical axis is closest to perpendicular to local v (Spec 3.2.3).
    w_order = sorted(
        range(len(views)),
        key=lambda i: abs(float(views[i].T_world_from_cam_cv[:3, 2] @ v_axis)),
    )
    width = None
    for idx in w_order:
        cam, mask = views[idx], np.asarray(masks[idx], dtype=bool)
        v2d = _projected_axis_2d(p1, v_axis, cam)
        if v2d is None:
            v2d = np.array([1.0, 0.0])
        u2d = _projected_axis_2d(p1, _unit(T_part[:3, 0]), cam)
        perp_u2d = np.array([-u2d[1], u2d[0]]) if u2d is not None else None
        # Try anchor p1; if p1 sits right on a silhouette edge, probe midpoint of (p1, p2).
        for probe_3d in (p1, 0.5 * (p1 + p2)):
            uv_probe = np.array(project_3d_to_2d(probe_3d, cam)[:2])
            z = project_3d_to_2d(probe_3d, cam)[2]
            if z <= 1e-6:
                continue
            chords_m = []
            for d2d in (v2d, perp_u2d):
                if d2d is None:
                    continue
                try:
                    chord = mask_chord(mask, uv_probe, direction=d2d, snap_px=3.0)
                except ValueError:
                    continue
                if np.linalg.norm(chord[1] - chord[0]) >= 3.0:
                    cand = float(np.linalg.norm((chord[1] - chord[0]) / cam.K.diagonal()[:2]) * z)
                    if np.isfinite(cand) and cand > 1e-4:
                        chords_m.append(cand)
            if chords_m:
                width = float(min(chords_m))
                break
        if width is not None:
            break
    if width is None or width <= 0:
        # Conservative fallback from mask area at p1 depth if anchor lies outside chord corridor.
        cam, mask = views[0], np.asarray(masks[0], dtype=bool)
        z = project_3d_to_2d(p1, cam)[2]
        _, _, bw, _ = cv2.boundingRect(mask.astype(np.uint8))
        width = float(max(bw, 2) * z / cam.K[0, 0])

    h_bottom = max(0.0, float(n_unit @ p1 + d_norm))

    # Height above p1 along +w: choose view whose optical axis is most perpendicular to w.
    h_order = sorted(
        range(len(views)),
        key=lambda i: abs(float(views[i].T_world_from_cam_cv[:3, 2] @ w_axis)),
    )
    h_top = 0.0
    for idx in h_order:
        cam, mask = views[idx], np.asarray(masks[idx], dtype=bool)
        w2d = _projected_axis_2d(p1, w_axis, cam)
        if w2d is None:
            continue
        uv1 = np.array(project_3d_to_2d(p1, cam)[:2])
        # Walk along +w_2d from uv1 through mask to find upper silhouette boundary.
        h_img, w_img = mask.shape
        t = np.arange(0.0, np.hypot(h_img, w_img) + 1.0, 0.5)
        ray_pts = uv1 + t[:, None] * w2d
        rx, ry = np.rint(ray_pts).astype(int).T
        in_bounds = (rx >= 0) & (rx < w_img) & (ry >= 0) & (ry < h_img)
        in_mask = np.zeros_like(in_bounds)
        in_mask[in_bounds] = mask[ry[in_bounds], rx[in_bounds]]
        if in_mask.any():
            last_idx = int(np.flatnonzero(in_mask)[-1])
            uv_top = ray_pts[last_idx]
            try:
                h_est = ray_line_param(p1, w_axis, uv_top, cam)
                h_top = max(0.0, float(h_est))
                break
            except ValueError:
                pass

    return PartScale(L=L, W=float(width), h_bottom=h_bottom, h_top=float(h_top))


def project_masks_to_table_cylinders(
    obstacle_masks: dict[str, np.ndarray] | list[np.ndarray],
    cam: CameraFrame,
    table_plane: tuple[np.ndarray, float],
):
    """Project 2D RGB obstacle masks onto vertical bounding cylinders resting on table_plane."""
    from .types import CylinderObstacle

    n, d_plane = table_plane
    n_unit = _unit(n)
    d_norm = float(d_plane) / float(np.linalg.norm(n))
    z_table = float(-d_norm / n_unit[2]) if abs(n_unit[2]) > 1e-6 else 0.0

    items = (
        list(obstacle_masks.items())
        if isinstance(obstacle_masks, dict)
        else [(f"obstacle_{i}", m) for i, m in enumerate(obstacle_masks)]
    )
    cylinders = []
    for name, raw in items:
        mask = np.asarray(raw, dtype=bool)
        ys, xs = np.where(mask)
        if len(xs) < 5:
            continue
        y_max = int(ys.max())
        base_sel = ys >= max(int(ys.min()), y_max - 2)
        u_base = float(np.median(xs[base_sel]))
        base_3d = ray_table_intersection(u_base, float(y_max), cam, table_plane)
        depth_m = project_3d_to_2d(base_3d, cam)[2]
        x, y, bw, _ = cv2.boundingRect(mask.astype(np.uint8))
        radius_m = float(0.5 * bw * depth_m / cam.K[0, 0])
        # The lowest silhouette row touches the front edge of the base; step inward along the
        # horizontal camera view direction by radius_m to estimate the cylinder axis center.
        cam_z = cam.T_world_from_cam_cv[:3, 2]
        cam_h = cam_z - float(cam_z @ n_unit) * n_unit
        cam_h_norm = float(np.linalg.norm(cam_h))
        center_3d = base_3d + (radius_m * cam_h / cam_h_norm if cam_h_norm > 1e-6 else 0.0)
        top_sel = ys <= min(y_max, int(ys.min()) + 2)
        u_top = float(np.median(xs[top_sel]))
        try:
            height_m = max(0.01, ray_line_param(center_3d, n_unit, (u_top, float(ys.min())), cam))
        except ValueError:
            height_m = float(max(1, y_max - int(ys.min())) * depth_m / cam.K[1, 1])
        cylinders.append(
            CylinderObstacle(
                center_xy=center_3d[:2].copy(),
                radius_m=radius_m,
                z_min=z_table,
                z_max=z_table + height_m,
                name=str(name),
            )
        )
    return cylinders


def check_gripper_reprojection(
    T_world_from_ee: np.ndarray,
    finger_offsets_ee: np.ndarray,
    cam: CameraFrame,
    obj_mask: np.ndarray,
    *,
    max_dist_px: float = 12.0,
):
    """Verify projected gripper fingertips against an RGB object mask."""
    from .types import ReprojReport, checked_pose

    T = checked_pose(T_world_from_ee)
    offsets = np.atleast_2d(np.asarray(finger_offsets_ee, dtype=float))
    mask = np.asarray(obj_mask, dtype=bool)
    h, w = mask.shape
    dist_map = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)

    uvs = []
    in_view = True
    overlap = 0
    min_dist = float("inf")
    for offset in offsets:
        pt = T[:3, 3] + T[:3, :3] @ offset
        u, v, z = project_3d_to_2d(pt, cam)
        uvs.append([u, v])
        if z <= 0 or not (0 <= u < w and 0 <= v < h):
            in_view = False
            continue
        xi, yi = int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))
        if mask[yi, xi]:
            overlap += 1
            min_dist = 0.0
        else:
            min_dist = min(min_dist, float(dist_map[yi, xi]))
    projected = np.asarray(uvs, dtype=float)
    ok = in_view and min_dist <= max_dist_px
    return ReprojReport(
        in_view=in_view,
        overlap_count=overlap,
        min_dist_px=float(min_dist),
        projected_uvs=projected,
        ok=ok,
    )


@dataclass
class StereoMatch:
    pair: tuple
    xyz: np.ndarray
    bank: np.ndarray
    line: np.ndarray
    samples: np.ndarray
    scores: np.ndarray
    diagnostics: dict


def stereo_match(
    client,
    views,
    masks,
    uv,
    table_z,
    *,
    z_range=(0.0, 0.40),
    num_samples=512,
    domain=None,
    canonical_uv2=None,
    use_canonical=False,
    min_angle_deg=10.0,
):
    """Pure 1D epipolar correspondence in view 2 inside the table-height slab and object mask.

    No analytical height-plane penalty is applied: Route A/C picks the unconstrained 1D DINO
    maximum along the epipolar segment; Route B intersects the epipolar segment with the
    canonical 2D PCA contour prediction in view 2.
    """
    a, b = views
    table_plane = table_z if isinstance(table_z, tuple) else ([0.0, 0.0, 1.0], -float(table_z))
    line = sample_epipolar_segment(uv, a, b, table_plane, z_range=z_range, num_samples=num_samples)
    query_line = np.asarray(line, dtype=float).reshape(-1, 2)
    mask2 = np.asarray(masks[1], dtype=bool)
    if len(query_line):
        x, y = np.rint(query_line).astype(int).T
        h, w = mask2.shape
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if domain is not None:
            area = mask2 & np.asarray(domain, dtype=bool)
        else:
            area = mask2
        valid[valid] &= area[y[valid], x[valid]]
        query_line = query_line[valid]
    if not len(query_line):
        raise StereoFailure("Empty epipolar support")

    q = client.dino_features(a.rgb, masks[0], [uv])
    try:
        match = client.dino_match_epipolar(b.rgb, masks[1], q, query_line)
    except RuntimeError as exc:
        if "HTTP 422" not in str(exc):
            raise
        raise StereoFailure("No valid epipolar correspondence") from exc
    xy = np.asarray(match["samples"], dtype=float)
    cosine = np.asarray(match["scores"], dtype=float)
    dino_idx = int(cosine.argmax())

    if use_canonical and canonical_uv2 is not None:
        dists = np.linalg.norm(xy - np.asarray(canonical_uv2, dtype=float), axis=1)
        i = int(dists.argmin())
        mode = "epipolar_canonical"
        canonical_dist_px = float(dists[i])
    else:
        i = dino_idx
        mode = "epipolar_dino"
        canonical_dist_px = None

    pair = (tuple(np.asarray(uv, dtype=float).tolist()), tuple(xy[i].tolist()))
    xyz, error, parallax = triangulate_checked(
        list(zip(views, pair, strict=True)), min_angle_deg=min_angle_deg
    )
    bank = np.vstack([q, client.dino_features(b.rgb, masks[1], [xy[i]])])
    diag = dict(
        uv=np.asarray(pair).tolist(),
        mode=mode,
        raw_peak=float(match["peak_score"]),
        chosen_score=float(cosine[i]),
        dino_peak_uv=xy[dino_idx].tolist(),
        canonical_dist_px=canonical_dist_px,
        sample_count=int(len(xy)),
        reprojection_px=float(error),
        angle_deg=float(parallax),
    )
    return StereoMatch(pair, xyz, bank, np.asarray(line, dtype=float), xy, cosine, diag)


def segment_scene(client, views, prompts, table_z, out=None, report=None, *, confirmed=None):
    """Confirm instances in order using epipolar-band + mutual-exclusion ranking."""
    confirmed = list(confirmed) if confirmed is not None else []
    results = []
    for prompt in prompts:
        masks = []
        for i, view in enumerate(views):
            stem = prompt.replace(" ", "_") + "_" + view.name
            known = [pair[i] for pair in confirmed]
            band = None
            if i:
                band, _ = epipolar_band(views, masks[0], table_z)
            try:
                proposals = client.segment(view.rgb, prompt, top_k=5)
            except RuntimeError as exc:
                if "HTTP 422" not in str(exc):
                    raise
                raise StereoFailure(f"Missing segmentation candidates for {prompt}") from exc
            best, rows = rank_masks(proposals, known, band)
            if out is not None:
                overlay = view.rgb[:, :, ::-1].copy()
                if band is not None:
                    overlay[band] = (overlay[band] * 0.5 + np.array([105, 60, 0])).astype(np.uint8)
                for k, candidate in enumerate(proposals, 1):
                    ok = best and k == best[1]
                    color = (0, 255, 0) if ok else (0, 40, 255)
                    mask = candidate["mask"].astype(np.uint8)
                    cv2.imwrite(str(out / f"{stem}_candidate_{k}.png"), mask * 255)
                    cv2.drawContours(
                        overlay,
                        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                        -1,
                        color,
                        1,
                    )
                    cv2.putText(
                        overlay,
                        str(k),
                        tuple(candidate["bbox"][:2]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                    )
                cv2.imwrite(str(out / f"{stem}_candidates.png"), overlay)
            diag = report.setdefault("segment", {})[stem] = dict(candidates=rows) if report is not None else {}
            if best is None:
                raise StereoFailure(f"No mutually exclusive candidate on {stem}")
            _, rank, result = best
            raw = result.pop("mask")
            diag.update(result, rank=rank)
            if out is not None:
                cv2.imwrite(str(out / (stem + "_mask.png")), raw.astype(np.uint8) * 255)
            masks.append(raw)
        confirmed.append(masks)
        results.append(masks)
    return results
