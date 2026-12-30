"""Noise-robust 3D point-cloud geometric archetype extractors.

All functions operate purely on camera-visible Object3D/Scene3D point clouds with
statistical outlier filtering, quantile slicing, RANSAC/soft-L1 circle fitting, and PCA.
Zero simulator imports and zero task/object hardcoding.
"""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .types import Object3D, ObstacleCylinder, PartFrame, Scene3D


def filter_outliers(points: np.ndarray, *, k: int = 8, sigma: float = 2.5) -> np.ndarray:
    """Remove isolated statistical outliers using k-NN distance MAD threshold."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n < max(6, k + 1):
        return pts
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=min(k + 1, n))
    mean_d = dists[:, 1:].mean(axis=1)
    med = float(np.median(mean_d))
    mad = float(np.median(np.abs(mean_d - med))) * 1.4826
    thresh = med + sigma * max(mad, 0.002)
    kept = pts[mean_d <= thresh]
    return kept if len(kept) >= max(6, n // 3) else pts


def fit_circle_2d_robust(
    xy: np.ndarray,
    *,
    r_bounds: tuple[float, float] = (0.008, 0.12),
    inlier_tol: float = 0.004,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Fit a 2D circle (center_xy, radius, residual_rms) on a noisy partial arc."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        c = pts.mean(axis=0) if n > 0 else np.zeros(2, dtype=np.float64)
        return c, float(r_bounds[0]), 0.0

    r_min, r_max = r_bounds
    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_c = pts.mean(axis=0)
    best_r = float(np.clip(np.median(np.linalg.norm(pts - best_c, axis=1)), r_min, r_max))

    n_iters = min(200, max(60, n))
    for _ in range(n_iters):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        A = np.array([2.0 * (p2 - p1), 2.0 * (p3 - p1)], dtype=np.float64)
        if abs(float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])) < 1e-8:
            continue
        b = np.array([p2 @ p2 - p1 @ p1, p3 @ p3 - p1 @ p1], dtype=np.float64)
        c = np.linalg.solve(A, b)
        r = float(np.linalg.norm(p1 - c))
        if not (r_min <= r <= r_max):
            continue
        err = np.abs(np.linalg.norm(pts - c, axis=1) - r)
        inliers = err < inlier_tol
        score = float(np.sum(inliers)) - 0.1 * float(np.mean(err[inliers])) if np.any(inliers) else 0.0
        if score > best_score:
            best_score = score
            best_c = c
            best_r = r

    err = np.abs(np.linalg.norm(pts - best_c, axis=1) - best_r)
    inlier_pts = pts[err < max(inlier_tol * 2.0, 0.008)]
    if len(inlier_pts) < 5:
        inlier_pts = pts

    def _resid(params):
        cx, cy, rad = params
        return np.hypot(inlier_pts[:, 0] - cx, inlier_pts[:, 1] - cy) - rad

    res = least_squares(
        _resid,
        x0=np.array([best_c[0], best_c[1], best_r], dtype=np.float64),
        bounds=(
            [best_c[0] - 0.15, best_c[1] - 0.15, r_min],
            [best_c[0] + 0.15, best_c[1] + 0.15, r_max],
        ),
        loss="soft_l1",
        f_scale=0.003,
        max_nfev=60,
    )
    c_opt = res.x[:2]
    r_opt = float(res.x[2])
    rms = float(np.sqrt(np.mean(_resid(res.x) ** 2)))
    return c_opt, r_opt, rms


def _frame_from_axes(pos: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Build a right-handed 4x4 transform with columns [u, v, w] (u = v x w)."""
    w_n = np.asarray(w, dtype=np.float64)
    w_n = w_n / max(float(np.linalg.norm(w_n)), 1e-12)
    v_proj = np.asarray(v, dtype=np.float64) - float(np.dot(v, w_n)) * w_n
    if np.linalg.norm(v_proj) < 1e-9:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(w_n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v_proj = fallback - float(np.dot(fallback, w_n)) * w_n
    v_n = v_proj / float(np.linalg.norm(v_proj))
    u_n = np.cross(v_n, w_n)
    u_n = u_n / max(float(np.linalg.norm(u_n)), 1e-12)
    if u is not None and float(np.dot(u_n, u)) < 0.0:
        u_n = -u_n
        v_n = -v_n
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = u_n
    T[:3, 1] = v_n
    T[:3, 2] = w_n
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def _obj_tag(obj: Object3D) -> str:
    return f"obj_{obj.instance_id}"


def fit_constricted_neck(obj: Object3D) -> PartFrame:
    """Locate the narrowest upper horizontal cross-section via quantile slices + circle fitting."""
    pts = filter_outliers(obj.points_xyz)
    if len(pts) < 15:
        return PartFrame.from_geometry(
            np.eye(4), symmetry="axial_w", scale=(0.0, 0.0, 0.0), valid=False,
            obj=_obj_tag(obj), part="neck", instance_id=obj.instance_id,
        )

    z = pts[:, 2]
    z_bot = float(np.percentile(z, 2.0))
    z_top = float(np.percentile(z, 98.5))
    H = max(z_top - z_bot, 0.01)

    # Scan upper half slices to locate the constricted neck region below the top lip.
    z_lo = z_bot + 0.50 * H
    z_hi = z_top - max(0.012, 0.06 * H)
    if z_hi <= z_lo:
        z_lo, z_hi = z_bot + 0.35 * H, z_top - 0.005

    n_slices = 10
    band_half = max(0.008, 0.06 * H)
    candidates: list[tuple[float, float, np.ndarray]] = []
    for idx, zc in enumerate(np.linspace(z_lo, z_hi, n_slices)):
        sl = pts[(z >= zc - band_half) & (z <= zc + band_half)]
        if len(sl) < 10:
            continue
        c_xy, rad, rms = fit_circle_2d_robust(sl[:, :2], r_bounds=(0.008, 0.08), seed=42 + idx)
        if rms < 0.008:
            candidates.append((rad, float(zc), c_xy))

    if not candidates:
        c_xy, rad, _ = fit_circle_2d_robust(pts[z >= z_lo, :2], r_bounds=(0.008, 0.08), seed=7)
        best_r, best_z, best_c = rad, 0.5 * (z_lo + z_hi), c_xy
    else:
        min_r = min(c[0] for c in candidates)
        # Among near-minimum radius slices (within 2.5 mm), pick the median height for stable grip.
        near_min = [c for c in candidates if c[0] <= min_r + 0.0025]
        near_min.sort(key=lambda c: c[1])
        chosen = near_min[len(near_min) // 2]
        best_r, best_z, best_c = chosen

    pos = np.array([best_c[0], best_c[1], best_z], dtype=np.float64)
    # Horizontal front-facing approach (+w toward -Y unobstructed side) keeps wrist within reach
    # and aligns jaw closing axis v horizontally across the narrowest neck cross-section.
    w = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    v = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    u = np.cross(v, w)  # [0, 0, +1] along vertical shaft axis
    T = _frame_from_axes(pos, u, v, w)
    diam = 2.0 * best_r
    return PartFrame.from_geometry(
        T,
        symmetry="none",
        scale=(diam, diam, H),
        z_top=z_top,
        valid=True,
        obj=_obj_tag(obj),
        part="neck",
        instance_id=obj.instance_id,
    )


def fit_circular_rim(
    obj: Object3D,
    *,
    toward_pt: np.ndarray | None = None,
    avoid_pts: np.ndarray | None = None,
    grasp_mode: bool = False,
) -> PartFrame:
    """Fit a circular top opening from the upper quantile band of a visible surface cloud."""
    pts = filter_outliers(obj.points_xyz)
    if len(pts) < 12:
        return PartFrame.from_geometry(
            np.eye(4), symmetry="axial_w", scale=(0.0, 0.0, 0.0), valid=False,
            obj=_obj_tag(obj), part="rim", instance_id=obj.instance_id,
        )

    z = pts[:, 2]
    z_bot = float(np.percentile(z, 2.0))
    z_top = float(np.percentile(z, 98.5))
    H = max(z_top - z_bot, 0.01)

    band = pts[z >= z_top - 0.014]
    if len(band) < 14:
        band = pts[z >= z_top - 0.025]
    if len(band) < 8:
        band = pts

    fit_band = band
    if avoid_pts is not None:
        av = np.asarray(avoid_pts, dtype=np.float64).reshape(-1, 3)
        if len(av) > 0:
            av_c = av[:, :2].mean(axis=0)
            keep = np.linalg.norm(fit_band[:, :2] - av_c, axis=1) > 0.018
            if np.sum(keep) >= 10:
                fit_band = fit_band[keep]

    c_xy, rad, _ = fit_circle_2d_robust(fit_band[:, :2], r_bounds=(0.008, 0.11), seed=19)

    if grasp_mode:
        # Select a camera-visible rim wall point away from avoid_pts (e.g. side protrusion).
        vis_angles = np.arctan2(fit_band[:, 1] - c_xy[1], fit_band[:, 0] - c_xy[0])
        avoid_dirs = []
        if avoid_pts is not None:
            av = np.asarray(avoid_pts, dtype=np.float64).reshape(-1, 3)
            for p in av:
                d = p[:2] - c_xy
                if np.linalg.norm(d) > 1e-4:
                    avoid_dirs.append(d / np.linalg.norm(d))

        best_ang = float(vis_angles[0])
        best_score = -1e9
        for ang in np.linspace(-np.pi, np.pi, 72, endpoint=False):
            # Require visible point support near this angle on the rim.
            ang_diff = np.abs(np.arctan2(np.sin(vis_angles - ang), np.cos(vis_angles - ang)))
            support = int(np.sum(ang_diff < np.deg2rad(14.0)))
            if support < 2:
                continue
            r_dir = np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
            score = 0.05 * min(support, 20)
            for ad in avoid_dirs:
                # Prefer directly opposite (dot = -1) to the avoided feature.
                score += -1.5 * float(r_dir @ ad)
            if toward_pt is not None:
                td = np.asarray(toward_pt, dtype=np.float64).reshape(-1)[:2] - c_xy
                if np.linalg.norm(td) > 1e-4:
                    score += 0.4 * float(r_dir @ (td / np.linalg.norm(td)))
            if score > best_score:
                best_score = score
                best_ang = float(ang)

        r_hat = np.array([np.cos(best_ang), np.sin(best_ang), 0.0], dtype=np.float64)
        grasp_depth = min(0.018, 0.28 * H)
        pos = np.array([c_xy[0] + rad * r_hat[0], c_xy[1] + rad * r_hat[1], z_top - grasp_depth], dtype=np.float64)
        w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v = r_hat  # Gripper closes radially across the rim wall.
        u = np.cross(v, w)
        T = _frame_from_axes(pos, u, v, w)
        return PartFrame.from_geometry(
            T,
            symmetry="flip_180",
            scale=(0.028, 0.036, H),
            z_top=z_top,
            valid=True,
            obj=_obj_tag(obj),
            part="rim_grasp",
            instance_id=obj.instance_id,
        )

    if toward_pt is not None:
        td = np.asarray(toward_pt, dtype=np.float64).reshape(-1)[:2] - c_xy
        norm = float(np.linalg.norm(td))
        u_xy = td / norm if norm > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        pos = np.array([c_xy[0] + rad * u_xy[0], c_xy[1] + rad * u_xy[1], z_top], dtype=np.float64)
        w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u = np.array([u_xy[0], u_xy[1], 0.0], dtype=np.float64)
        v = np.cross(w, u)  # Right-handed: v x w = u, +rot(v) tilts +w toward +u.
        T = _frame_from_axes(pos, u, v, w)
        diam = 2.0 * rad
        return PartFrame.from_geometry(
            T,
            symmetry="none",
            scale=(diam, diam, H),
            z_top=z_top,
            valid=True,
            obj=_obj_tag(obj),
            part="rim_edge",
            instance_id=obj.instance_id,
        )

    pos = np.array([c_xy[0], c_xy[1], z_top], dtype=np.float64)
    T = _frame_from_axes(pos, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    diam = 2.0 * rad
    return PartFrame.from_geometry(
        T,
        symmetry="axial_w",
        scale=(diam, diam, H),
        z_top=z_top,
        valid=True,
        obj=_obj_tag(obj),
        part="opening",
        instance_id=obj.instance_id,
    )


def fit_protruding_loop(obj: Object3D, part_key: str = "handle") -> PartFrame:
    """Fit a protruding side loop purely from visible loop points and body center.

    Canonical axes:
      +w: loop aperture normal (threads along a protruding peg's +w axis)
      +u: radial outward from body center through loop center (points up when hung)
      +v: w x u (right-handed)
      symmetry: "flip_180" (can thread from either face of the loop while keeping +u up)
    """
    pts = filter_outliers(obj.points_xyz)
    loop_raw = obj.parts.get(part_key)
    if loop_raw is None or len(loop_raw) < 6 or len(pts) < 15:
        return PartFrame.from_geometry(
            np.eye(4), symmetry="flip_180", scale=(0.0, 0.0, 0.0), valid=False,
            obj=_obj_tag(obj), part=part_key, instance_id=obj.instance_id,
        )

    loop_pts = filter_outliers(loop_raw, k=min(6, len(loop_raw) - 1))
    z_lo, z_hi = np.percentile(pts[:, 2], [12.0, 92.0])
    mid = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
    body_c, body_r, _ = fit_circle_2d_robust(mid[:, :2], r_bounds=(0.015, 0.09), seed=31)

    loop_med = np.median(loop_pts, axis=0)
    radial = loop_med[:2] - body_c
    r_norm = float(np.linalg.norm(radial))
    if r_norm < 1e-4:
        return PartFrame.from_geometry(
            np.eye(4), symmetry="flip_180", scale=(0.0, 0.0, 0.0), valid=False,
            obj=_obj_tag(obj), part=part_key, instance_id=obj.instance_id,
        )
    r_xy = radial / r_norm
    # Loop aperture center sits between outer wall (body_r) and loop outer extremity.
    r_outer = float(np.percentile(np.linalg.norm(loop_pts[:, :2] - body_c, axis=1), 90.0))
    r_center = body_r + 0.52 * max(0.008, r_outer - body_r)
    z_center = float(np.median(loop_pts[:, 2]))
    pos = np.array([body_c[0] + r_center * r_xy[0], body_c[1] + r_center * r_xy[1], z_center], dtype=np.float64)

    u = np.array([r_xy[0], r_xy[1], 0.0], dtype=np.float64)
    w = np.array([-r_xy[1], r_xy[0], 0.0], dtype=np.float64)
    v = np.cross(w, u)
    T = _frame_from_axes(pos, u, v, w)

    span_r = max(0.015, r_outer - body_r)
    span_z = max(0.02, float(np.percentile(loop_pts[:, 2], 95.0) - np.percentile(loop_pts[:, 2], 5.0)))
    z_top = float(np.percentile(pts[:, 2], 98.5))
    return PartFrame.from_geometry(
        T,
        symmetry="flip_180",
        scale=(span_r, span_z, span_z),
        z_top=z_top,
        valid=True,
        obj=_obj_tag(obj),
        part=part_key,
        instance_id=obj.instance_id,
    )


def fit_protruding_pegs(obj: Object3D, *, min_points: int = 12) -> list[PartFrame]:
    """Fit visible protruding branches/pegs on a stand purely via PCA on visible sub-clouds.

    Canonical axes:
      +w: outward oblique peg axis (from central column toward peg tip; approach along -w)
      +u: upward perpendicular to peg axis (gravity-opposing side)
      +v: w x u (right-handed)
    """
    pts = filter_outliers(obj.points_xyz)
    if len(pts) < 20 or not obj.parts:
        return []

    z_base = float(np.percentile(pts[:, 2], 5.0))
    above = pts[pts[:, 2] > z_base + 0.04]
    if len(above) < 10:
        above = pts
    center_xy = np.median(above[:, :2], axis=0)
    for _ in range(3):
        r = np.linalg.norm(above[:, :2] - center_xy, axis=1)
        core = above[r < max(0.025, float(np.percentile(r, 40.0)))]
        if len(core) >= 8:
            center_xy = np.median(core[:, :2], axis=0)

    pegs: list[PartFrame] = []
    for key in sorted(obj.parts.keys()):
        raw = obj.parts[key]
        if len(raw) < min_points:
            continue
        cl = filter_outliers(raw, k=min(6, len(raw) - 1))
        if len(cl) < min_points:
            continue
        mean = cl.mean(axis=0)
        centered = cl - mean
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0].astype(np.float64)
        outward_xy = mean[:2] - center_xy
        if np.linalg.norm(outward_xy) < 0.012:
            continue
        if float(np.dot(axis[:2], outward_xy)) < 0.0:
            axis = -axis
        if axis[2] < -0.15:
            # Reject inverted/downward noise clusters.
            continue
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)

        proj = centered @ axis
        p_lo, p_hi = np.percentile(proj, [10.0, 90.0])
        branch_len = max(0.025, float(p_hi - p_lo))
        # Rest point sits at ~50% along the visible branch so loops seat deeply past the tip.
        s_anchor = p_lo + 0.50 * (p_hi - p_lo)
        pos = mean + s_anchor * axis

        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_raw = up - float(np.dot(up, axis)) * axis
        if np.linalg.norm(u_raw) < 1e-6:
            u_raw = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u = u_raw / float(np.linalg.norm(u_raw))
        v = np.cross(axis, u)
        T = _frame_from_axes(pos, u, v, axis)
        pegs.append(
            PartFrame.from_geometry(
                T,
                symmetry="none",
                scale=(branch_len, 0.016, 0.016),
                z_top=float(np.percentile(cl[:, 2], 95.0)),
                valid=True,
                obj=_obj_tag(obj),
                part=key,
                instance_id=obj.instance_id,
            )
        )

    # Sort by reachability: lower & front-facing (-Y) pegs first.
    pegs.sort(key=lambda pf: (float(pf.pos[2]), float(pf.pos[1])))
    return pegs


def build_obstacle_cylinders(
    scene: Scene3D,
    ignore_instance_ids: Sequence[int] = (),
    *,
    table_clearance_m: float = 0.008,
) -> list[ObstacleCylinder]:
    """Derive compact 2.5D vertical obstacle cylinders from visible non-ignored Object3D clouds."""
    ignored = set(ignore_instance_ids)
    cylinders: list[ObstacleCylinder] = []

    for obj in scene.objects:
        if obj.instance_id in ignored:
            continue
        pts = obj.points_xyz[obj.points_xyz[:, 2] > scene.table_z + table_clearance_m]
        if len(pts) < 10:
            continue
        pts = filter_outliers(pts, k=min(8, len(pts) - 1))
        if len(pts) < 8:
            continue

        z_top = float(np.percentile(pts[:, 2], 98.0))
        z_min = float(np.percentile(pts[:, 2], 2.0))
        xy = pts[:, :2]
        mean_xy = xy.mean(axis=0)
        _, _, vt = np.linalg.svd(xy - mean_xy, full_matrices=False)
        proj = (xy - mean_xy) @ vt.T
        span_major = float(np.percentile(proj[:, 0], 98.0) - np.percentile(proj[:, 0], 2.0))
        span_minor = float(np.percentile(proj[:, 1], 98.0) - np.percentile(proj[:, 1], 2.0))

        # Split wide elongated obstacles into 2-3 compact sub-cylinders to avoid excessive detours.
        if span_major > 0.18 and span_major / max(span_minor, 0.02) > 1.6:
            n_sub = 3 if span_major > 0.38 else 2
            edges = np.linspace(float(np.percentile(proj[:, 0], 1.0)), float(np.percentile(proj[:, 0], 99.0)), n_sub + 1)
            for k in range(n_sub):
                mask = (proj[:, 0] >= edges[k]) & (proj[:, 0] <= edges[k + 1])
                sub = pts[mask]
                if len(sub) < 5:
                    continue
                c_xy = sub[:, :2].mean(axis=0)
                rad = float(np.percentile(np.linalg.norm(sub[:, :2] - c_xy, axis=1), 98.0))
                cylinders.append(
                    ObstacleCylinder(
                        center_xy=c_xy,
                        radius=max(rad, 0.015),
                        z_top=float(np.percentile(sub[:, 2], 98.0)),
                        no_fly=False,
                        name=f"{obj.category}_{obj.instance_id}_{k}",
                        z_min=float(np.percentile(sub[:, 2], 2.0)),
                    )
                )
        else:
            c_xy = np.median(xy, axis=0)
            rad = float(np.percentile(np.linalg.norm(xy - c_xy, axis=1), 98.0))
            cylinders.append(
                ObstacleCylinder(
                    center_xy=c_xy,
                    radius=max(rad, 0.012),
                    z_top=z_top,
                    no_fly=False,
                    name=f"{obj.category}_{obj.instance_id}",
                    z_min=z_min,
                )
            )

    return cylinders


def _seg_circle_dist(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[float, float]:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom < 1e-12 else float(np.clip(((c - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - c)), t


def check_cylinder_collision(
    p0: Sequence[float],
    p1: Sequence[float],
    obstacles: Sequence[ObstacleCylinder],
    *,
    clearance: float = 0.04,
    z_check: float | None = None,
) -> list[ObstacleCylinder]:
    """Return obstacles whose inflated 2D disk intersects XY segment p0->p1."""
    a = np.asarray(p0, dtype=np.float64).reshape(-1)[:2]
    b = np.asarray(p1, dtype=np.float64).reshape(-1)[:2]
    hits: list[ObstacleCylinder] = []
    for cyl in obstacles:
        if z_check is not None and (not cyl.no_fly) and cyl.z_top + 0.02 < z_check:
            continue
        r_eff = cyl.radius + float(clearance)
        if _seg_circle_dist(a, b, cyl.center_xy)[0] >= r_eff:
            continue
        if min(np.linalg.norm(a - cyl.center_xy), np.linalg.norm(b - cyl.center_xy)) < r_eff * 0.85:
            continue
        hits.append(cyl)
    return hits


def compute_detour_xy(
    p0: Sequence[float],
    p1: Sequence[float],
    obstacles: Sequence[ObstacleCylinder],
    *,
    clearance: float = 0.05,
    table_z: float = 0.765,
    max_lift_z: float | None = None,
) -> dict:
    """Suggest safe cruise height and optional XY tangent detour around blocking cylinders."""
    p0a = np.asarray(p0, dtype=np.float64).reshape(-1)[:3]
    p1a = np.asarray(p1, dtype=np.float64).reshape(-1)[:3]
    z_cap = (table_z + 0.24) if max_lift_z is None else float(max_lift_z)
    z_cruise = max(float(p0a[2]), float(p1a[2]), table_z + 0.12)
    hits = check_cylinder_collision(p0a, p1a, obstacles, clearance=clearance)
    tall: list[tuple[ObstacleCylinder, float]] = []
    a, b = p0a[:2], p1a[:2]
    for cyl in hits:
        if (not cyl.no_fly) and cyl.z_top + 0.045 <= z_cap:
            z_cruise = max(z_cruise, cyl.z_top + 0.045)
        else:
            tall.append((cyl, _seg_circle_dist(a, b, cyl.center_xy)[1]))
    detour: list[np.ndarray] = []
    if tall:
        cyl = min(tall, key=lambda item: item[1])[0]
        ab = b - a
        norm = float(np.linalg.norm(ab))
        if norm > 1e-6:
            perp = np.array([-ab[1], ab[0]], dtype=np.float64) / norm
            r_clr = cyl.radius + float(clearance) + 0.02
            cands = (cyl.center_xy + r_clr * perp, cyl.center_xy - r_clr * perp)

            def _cost(pt: np.ndarray) -> float:
                pen = (1.0 + (-0.38 - pt[1]) * 5.0) if pt[1] < -0.38 else 0.0
                pen += (1.0 + (abs(pt[0]) - 0.58) * 5.0) if abs(pt[0]) > 0.58 else 0.0
                return float(np.linalg.norm(pt - a) + np.linalg.norm(b - pt)) + pen

            detour.append(min(cands, key=_cost))
    return {"z_cruise": float(z_cruise), "detour_xy": detour, "collisions": [c.name for c in hits]}
