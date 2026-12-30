"""Visible-surface 3D oracle provider simulating zero-error RGB multi-view reconstruction.

Strictly isolated in envs/oracle/. Outputs only camera-visible outer surface points and
purely geometric visible part sub-clouds; never exposes occluded shells, internal names,
fluid particles, prohibited zones, joint limits, or metadata 6D transforms.
"""

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from ...core.perception_base import PerceptionProvider
from ...core.types import CameraFrame, Object3D, Scene3D

_SEMANTIC_CATEGORY_MAP = {
    "wuliangye": "bottle",
    "goblet": "cup",
    "cup_holder": "mug_rack",
}


def _pose_to_T(pos, quat_wxyz) -> np.ndarray:
    """Single pose conversion entry: normalize Tensor/ndarray and wxyz -> xyzw in float64."""
    if hasattr(pos, "detach"):
        pos = pos.detach().cpu().numpy()
    if hasattr(quat_wxyz, "detach"):
        quat_wxyz = quat_wxyz.detach().cpu().numpy()
    p = np.asarray(pos, dtype=np.float64).reshape(-1)[:3]
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Degenerate quaternion in _pose_to_T")
    q = q / norm
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = p
    return T


def _sample_triangles_deterministic(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    spacing_m: float = 0.0025,
    max_points: int = 14000,
    seed: int = 0,
) -> np.ndarray:
    """Uniform area-weighted deterministic surface sampling over mesh triangles."""
    if len(verts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(faces) == 0:
        return np.asarray(verts, dtype=np.float64)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if total_area <= 1e-12:
        return np.asarray(verts, dtype=np.float64)

    n_samples = int(np.clip(round(total_area / (spacing_m * spacing_m)), 200, max_points))
    probs = areas / total_area
    rng = np.random.default_rng(seed)
    tri_idx = rng.choice(len(faces), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    if len(verts) <= 4000:
        pts = np.vstack((verts, pts))
    return pts.astype(np.float64, copy=False)


def _voxel_downsample(points: np.ndarray, voxel_size: float = 0.0025) -> np.ndarray:
    """Deterministic centroid voxel downsampling."""
    if len(points) == 0 or voxel_size <= 0:
        return np.asarray(points, dtype=np.float64).reshape(-1, 3)
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    summed = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(summed, inv, points)
    return summed / counts[:, None]


def zbuffer_visible_mask(
    points_xyz: np.ndarray,
    cameras: Sequence[CameraFrame],
    *,
    stride_px: int = 3,
    depth_tol_m: float = 0.008,
    min_depth_m: float = 0.05,
) -> np.ndarray:
    """Vectorized multi-camera Z-buffer visibility culling for world 3D surface points."""
    n = len(points_xyz)
    if n == 0 or not cameras:
        return np.zeros(n, dtype=bool)
    visible = np.zeros(n, dtype=bool)
    pts = np.asarray(points_xyz, dtype=np.float64)

    for cam in cameras:
        H, W = cam.rgb.shape[:2]
        R = cam.T_world_from_cam_cv[:3, :3]
        t = cam.T_world_from_cam_cv[:3, 3]
        p_cam = (pts - t) @ R
        z = p_cam[:, 2]
        front = z > min_depth_m
        if not np.any(front):
            continue

        idx = np.nonzero(front)[0]
        pc = p_cam[idx]
        zc = pc[:, 2]
        u = cam.K[0, 0] * (pc[:, 0] / zc) + cam.K[0, 2]
        v = cam.K[1, 1] * (pc[:, 1] / zc) + cam.K[1, 2]
        in_img = (u >= 0.0) & (u < W) & (v >= 0.0) & (v < H)
        if not np.any(in_img):
            continue

        idx = idx[in_img]
        zc = zc[in_img]
        bu = np.floor(u[in_img] / stride_px).astype(np.int32)
        bv = np.floor(v[in_img] / stride_px).astype(np.int32)
        gw = int(np.ceil(W / stride_px))
        gh = int(np.ceil(H / stride_px))
        flat = bv * gw + bu

        min_z = np.full(gw * gh, np.inf, dtype=np.float64)
        np.minimum.at(min_z, flat, zc)
        visible[idx[zc <= min_z[flat] + depth_tol_m]] = True

    return visible


def _fit_circle_2d_ransac(xy: np.ndarray, *, seed: int = 0) -> tuple[np.ndarray, float]:
    """Robust 2D circle fit on a potentially partial arc + outlier protrusion."""
    if len(xy) < 6:
        c = xy.mean(axis=0)
        return c, float(np.median(np.linalg.norm(xy - c, axis=1)))
    rng = np.random.default_rng(seed)
    n = len(xy)
    best_inliers = -1
    best_c = xy.mean(axis=0)
    best_r = float(np.median(np.linalg.norm(xy - best_c, axis=1)))
    n_iters = min(120, max(30, n // 2))

    for _ in range(n_iters):
        i, j, k = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = xy[i], xy[j], xy[k]
        A = np.array([2.0 * (p2 - p1), 2.0 * (p3 - p1)], dtype=np.float64)
        if abs(np.linalg.det(A)) < 1e-8:
            continue
        b = np.array([p2 @ p2 - p1 @ p1, p3 @ p3 - p1 @ p1], dtype=np.float64)
        c = np.linalg.solve(A, b)
        r = float(np.linalg.norm(p1 - c))
        if not (0.015 <= r <= 0.12):
            continue
        err = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        inliers = int(np.sum(err < 0.004))
        if inliers > best_inliers:
            best_inliers = inliers
            best_c = c
            best_r = r

    # Refine on inliers via Kasa least squares.
    err = np.abs(np.linalg.norm(xy - best_c, axis=1) - best_r)
    inlier_xy = xy[err < 0.006]
    if len(inlier_xy) >= 6:
        M = np.column_stack((2.0 * inlier_xy, np.ones(len(inlier_xy))))
        rhs = np.sum(inlier_xy * inlier_xy, axis=1)
        sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        c_ref = sol[:2]
        r_ref = float(np.sqrt(max(1e-8, sol[2] + c_ref @ c_ref)))
        if 0.015 <= r_ref <= 0.12:
            best_c, best_r = c_ref, r_ref
    return best_c, best_r


def _euclidean_clusters(points: np.ndarray, radius_m: float = 0.015, min_size: int = 12) -> list[np.ndarray]:
    """Simple deterministic Euclidean connected-component clustering."""
    n = len(points)
    if n < min_size:
        return []
    diff = points[:, None, :] - points[None, :, :]
    adj = np.sum(diff * diff, axis=2) <= radius_m * radius_m
    visited = np.zeros(n, dtype=bool)
    clusters: list[np.ndarray] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            nbrs = np.nonzero(adj[cur] & (~visited))[0]
            visited[nbrs] = True
            stack.extend(nbrs.tolist())
        if len(comp) >= min_size:
            clusters.append(points[comp])
    clusters.sort(key=lambda c: (-float(c[:, 2].mean()), float(c[:, 0].mean())))
    return clusters


def segment_visible_parts(category: str, visible_pts: np.ndarray) -> dict[str, np.ndarray]:
    """Purely geometric RGB-equivalent part segmentation on already visibility-culled points."""
    if len(visible_pts) < 30:
        return {}
    if category == "mug":
        z_lo, z_hi = np.percentile(visible_pts[:, 2], [12.0, 92.0])
        mid = visible_pts[(visible_pts[:, 2] >= z_lo) & (visible_pts[:, 2] <= z_hi)]
        if len(mid) < 20:
            return {}
        center_xy, body_r = _fit_circle_2d_ransac(mid[:, :2], seed=len(visible_pts))
        dists = np.linalg.norm(visible_pts[:, :2] - center_xy, axis=1)
        protruding = visible_pts[dists > body_r + 0.007]
        clusters = _euclidean_clusters(protruding, radius_m=0.016, min_size=10)
        if not clusters:
            return {}
        best = max(clusters, key=len)
        return {"handle": best}

    if category in ("mug_rack", "cup_holder"):
        z_base = float(np.percentile(visible_pts[:, 2], 5.0))
        above_base = visible_pts[visible_pts[:, 2] > z_base + 0.045]
        if len(above_base) < 30:
            return {}
        # Central pole sits near the robust XY median of the upper structure.
        center_xy = np.median(above_base[:, :2], axis=0)
        for _ in range(3):
            r = np.linalg.norm(above_base[:, :2] - center_xy, axis=1)
            core = above_base[r < max(0.025, float(np.percentile(r, 40.0)))]
            if len(core) >= 10:
                center_xy = np.median(core[:, :2], axis=0)
        r = np.linalg.norm(above_base[:, :2] - center_xy, axis=1)
        pole_r = max(0.018, float(np.percentile(r, 35.0)))
        branch_pts = above_base[r > pole_r + 0.004]
        clusters = _euclidean_clusters(branch_pts, radius_m=0.016, min_size=12)
        return {f"branch_{idx}": cl for idx, cl in enumerate(clusters)}

    return {}


class VisibleSurfaceOracleProvider(PerceptionProvider):
    """Zero-error multi-view visible surface oracle backed by RoboDojo USD meshes + Z-buffer."""

    def __init__(
        self,
        adapter,
        *,
        voxel_size_m: float = 0.0025,
        stride_px: int = 3,
        depth_tol_m: float = 0.008,
        min_visible_points: int = 15,
    ):
        self.adapter = adapter
        self.voxel_size_m = float(voxel_size_m)
        self.stride_px = int(stride_px)
        self.depth_tol_m = float(depth_tol_m)
        self.min_visible_points = int(min_visible_points)
        self.last_stats: dict = {}

    @staticmethod
    def _resolve_category(raw_category: str, target_categories: Sequence[str] | None) -> tuple[str, bool]:
        targets = set(target_categories or ())
        if raw_category == "mug":
            if "mug" in targets:
                return "mug", True
            if "cup" in targets:
                return "cup", True
            return "mug", False
        mapped = _SEMANTIC_CATEGORY_MAP.get(raw_category, raw_category)
        if mapped in targets:
            return mapped, True
        if raw_category in targets:
            return raw_category, True
        return mapped, False

    @staticmethod
    def _extract_prim_surface_points(stage, prim_path: str, env_origin: np.ndarray, seed: int) -> np.ndarray:
        import omni.usd
        from pxr import Usd, UsdGeom

        root = stage.GetPrimAtPath(prim_path)
        if not root or not root.IsValid():
            return np.empty((0, 3), dtype=np.float64)

        clouds = []
        sub_idx = 0
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility(Usd.TimeCode.Default()) == UsdGeom.Tokens.invisible:
                continue
            mesh = UsdGeom.Mesh(prim)
            raw_pts = mesh.GetPointsAttr().Get()
            if not raw_pts:
                continue
            pts_local = np.asarray(raw_pts, dtype=np.float64).reshape(-1, 3)
            tf = omni.usd.get_world_transform_matrix(prim)
            M = np.asarray(tf, dtype=np.float64)
            # pxr Gf.Matrix4d uses row-vector convention: p_world = p_local @ M[:3, :3] + M[3, :3]
            pts_world = pts_local @ M[:3, :3] + M[3, :3] - env_origin

            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            tris = []
            if counts and indices:
                counts_arr = np.asarray(counts, dtype=np.int64)
                idx_arr = np.asarray(indices, dtype=np.int64)
                if np.all(counts_arr == 3):
                    tris = idx_arr.reshape(-1, 3)
                else:
                    cursor = 0
                    tri_list = []
                    for c in counts_arr:
                        if c >= 3:
                            v0 = idx_arr[cursor]
                            for k in range(1, c - 1):
                                tri_list.append((v0, idx_arr[cursor + k], idx_arr[cursor + k + 1]))
                        cursor += c
                    tris = np.asarray(tri_list, dtype=np.int64) if tri_list else np.empty((0, 3), dtype=np.int64)
            else:
                tris = np.empty((0, 3), dtype=np.int64)

            sampled = _sample_triangles_deterministic(
                pts_world, tris, spacing_m=0.0025, max_points=12000, seed=seed + sub_idx * 31
            )
            if len(sampled):
                clouds.append(sampled)
            sub_idx += 1

        if not clouds:
            return np.empty((0, 3), dtype=np.float64)
        return np.vstack(clouds)

    def perceive_scene(self, target_categories: Sequence[str] | None = None) -> Scene3D:
        env = self.adapter.env
        sm = env.scene_manager
        lm = sm.layout_manager
        stage = sm.stage
        env_origin = sm.env_origins[0]
        if hasattr(env_origin, "detach"):
            env_origin = env_origin.detach().cpu().numpy()
        env_origin = np.asarray(env_origin, dtype=np.float64).reshape(-1)[:3]

        frames = self.adapter.get_rgb_observations()
        cameras = [frames[name] for name in ("cam_head", "cam_left_wrist", "cam_right_wrist") if name in frames]
        table_z = float(lm.table_info[0].get("height", 0.765))

        raw_entries: list[tuple[str, bool, np.ndarray]] = []
        # Include table surface as an occluder only (not emitted as an Object3D).
        all_clouds: list[np.ndarray] = []
        owner_ids: list[np.ndarray] = []

        rec_idx = 0
        for obj_type in ("Rigid", "Geometry", "Articulation"):
            for rec in lm.get_layout_records(0, obj_type):
                prim_path = rec.get("prim_path")
                if not prim_path:
                    continue
                inst_name = str(rec.get("inst_name") or "")
                raw_cat = rec.get("category") or rec.get("label")
                if not raw_cat and inst_name:
                    try:
                        raw_cat, _ = lm.decode_inst_name(inst_name)
                    except Exception:
                        raw_cat = "clutter"
                raw_cat = str(raw_cat or "clutter")
                cat, is_target = self._resolve_category(raw_cat, target_categories)
                pts = self._extract_prim_surface_points(stage, prim_path, env_origin, seed=1000 + rec_idx * 17)
                if len(pts) == 0:
                    continue
                all_clouds.append(pts)
                owner_ids.append(np.full(len(pts), len(raw_entries), dtype=np.int32))
                raw_entries.append((cat, is_target, pts))
                rec_idx += 1

        # Add table top grid as occluder (owner_id = -1) so underside points cannot peek through.
        tx, ty = np.meshgrid(np.linspace(-0.7, 0.7, 140), np.linspace(-0.6, 0.5, 110))
        table_pts = np.column_stack((tx.ravel(), ty.ravel(), np.full(tx.size, table_z, dtype=np.float64)))
        all_clouds.append(table_pts)
        owner_ids.append(np.full(len(table_pts), -1, dtype=np.int32))

        merged_pts = np.vstack(all_clouds)
        merged_owners = np.concatenate(owner_ids)
        vis_mask = zbuffer_visible_mask(
            merged_pts,
            cameras,
            stride_px=self.stride_px,
            depth_tol_m=self.depth_tol_m,
        )

        objects: list[Object3D] = []
        stats_by_cat: dict[str, list[int]] = {}
        next_id = 0
        for entry_idx, (cat, is_target, full_pts) in enumerate(raw_entries):
            sel = vis_mask & (merged_owners == entry_idx)
            vis_pts = merged_pts[sel]
            if len(vis_pts) < self.min_visible_points:
                continue
            down = _voxel_downsample(vis_pts, self.voxel_size_m)
            if len(down) < self.min_visible_points:
                continue
            parts = segment_visible_parts(cat, down) if is_target else {}
            objects.append(
                Object3D(
                    category=cat,
                    instance_id=next_id,
                    points_xyz=down,
                    parts=parts,
                    is_target=is_target,
                )
            )
            stats_by_cat.setdefault(cat, []).append(len(down))
            next_id += 1

        self.last_stats = {
            "visibility_mode": "multi_camera_zbuffer",
            "cameras": [c.name for c in cameras],
            "num_objects": len(objects),
            "points_by_category": stats_by_cat,
        }
        return Scene3D(objects=objects, table_z=table_z)
