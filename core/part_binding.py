"""Task-agnostic RGB part binding: full-mask SoM, 3-way routing, and 1D epipolar stereo."""

from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .part_memory import (
    AnchorVisualSpec,
    MaskPCA,
    PartMemoryEntry,
    contour_choice,
    pixels,
    route_metrics,
)
from .rgb_geometry import (
    StereoFailure,
    project_3d_to_2d,
    ray_table_intersection,
    stereo_match,
)


def _outer_contour_pixels(mask: np.ndarray) -> np.ndarray:
    mask_u8 = np.asarray(mask, dtype=np.uint8)
    eroded = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
    inner = eroded > 0
    if inner.sum() < 16:
        inner = mask_u8 > 0
    ring = inner & ~(cv2.erode(inner.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if ring.sum() < 8:
        ring = inner
    return pixels(ring)


def sample_mask_candidates(mask: np.ndarray, num_points: int = 12) -> np.ndarray:
    """Sample 8-12 well-separated dots covering medial axis and full outer contour of mask.

    Completely object- and task-agnostic: never restricts candidates to pre-solved regions
    or answer-grouped subsets.
    """
    if not 8 <= num_points <= 12:
        raise ValueError("SoM requires between 8 and 12 candidates")
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.sum() < num_points:
        raise StereoFailure("Object mask too small for SoM candidate sampling")

    basis = MaskPCA(mask_bool)
    mask_u8 = mask_bool.astype(np.uint8)
    dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    eroded = cv2.erode(mask_u8, np.ones((3, 3), np.uint8)) > 0
    inner = eroded if eroded.sum() >= num_points * 2 else mask_bool
    xy = pixels(inner)
    contour_xy = _outer_contour_pixels(mask_bool)

    proj = (xy - basis.mean) @ basis.axes.T
    s_min, s_max = float(proj[:, 0].min()), float(proj[:, 0].max())
    s_span = max(s_max - s_min, 1.0)
    c_proj = (contour_xy - basis.mean) @ basis.axes.T
    _, _, bw, bh = cv2.boundingRect(mask_u8)
    min_sep = max(3.0, 0.08 * float(np.hypot(bw, bh)))

    chosen: list[np.ndarray] = []

    def try_add(pt: np.ndarray, *, enforce_sep: bool = True) -> bool:
        p = np.rint(pt).astype(int)
        h, w = mask_bool.shape
        if not (0 <= p[0] < w and 0 <= p[1] < h and mask_bool[p[1], p[0]]):
            return False
        if any(int(c[0]) == int(p[0]) and int(c[1]) == int(p[1]) for c in chosen):
            return False
        if enforce_sep and chosen:
            if min(float(np.linalg.norm(p - c)) for c in chosen) < min_sep:
                return False
        chosen.append(p.astype(float))
        return True

    # 1) 4 medial-axis (skeleton) stations uniformly spaced along the major PCA axis.
    for q in (0.10, 0.35, 0.60, 0.85):
        s_target = s_min + q * s_span
        band = np.abs(proj[:, 0] - s_target) <= max(1.5, 0.08 * s_span)
        if not band.any():
            continue
        sub_xy = xy[band]
        scores = dist_map[sub_xy[:, 1].astype(int), sub_xy[:, 0].astype(int)]
        order = np.argsort(-scores)
        for idx in order:
            if try_add(sub_xy[idx]):
                break

    # 2) Boundary pairs on opposite sides at 3 stations along the major PCA axis.
    for q in (0.10, 0.48, 0.84):
        s_target = s_min + q * s_span
        band = np.abs(c_proj[:, 0] - s_target) <= max(2.0, 0.10 * s_span)
        if not band.any():
            continue
        sub_xy = contour_xy[band]
        sub_t = c_proj[band, 1]
        for idx in (int(np.argmin(sub_t)), int(np.argmax(sub_t))):
            if len(chosen) < num_points:
                try_add(sub_xy[idx])

    # 3) Farthest-point sampling across outer contour (and then interior) to fill all slots.
    for pool in (contour_xy, xy):
        while len(chosen) < num_points:
            if not chosen:
                try_add(pool[0], enforce_sep=False)
                continue
            existing = np.asarray(chosen, dtype=float)
            dists = np.linalg.norm(pool[:, None, :] - existing[None, :, :], axis=-1).min(axis=1)
            order = np.argsort(-dists)
            added = False
            for idx in order:
                if try_add(pool[idx], enforce_sep=False):
                    added = True
                    break
            if not added:
                break

    if len(chosen) < 8:
        raise StereoFailure(f"Only {len(chosen)} distinct SoM candidates sampled")
    pts = np.asarray(chosen[:num_points], dtype=float)
    # Deterministic spatial ordering (top-to-bottom, left-to-right), never answer-grouped.
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    return pts[order]


def candidate_span_metrics(mask: np.ndarray, points: np.ndarray) -> dict:
    """Measure how broadly SoM candidates cover the object mask bounding box."""
    _, _, bw, bh = cv2.boundingRect(np.asarray(mask, dtype=np.uint8))
    pts = np.asarray(points, dtype=float)
    span_x = float(np.ptp(pts[:, 0]))
    span_y = float(np.ptp(pts[:, 1]))
    diffs = pts[:, None, :] - pts[None, :, :]
    dmat = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    return dict(
        num_points=int(len(pts)),
        mask_w_px=int(bw),
        mask_h_px=int(bh),
        span_x_px=span_x,
        span_y_px=span_y,
        span_ratio_x=span_x / max(1.0, float(bw)),
        span_ratio_y=span_y / max(1.0, float(bh)),
        min_pairwise_px=float(dmat.min()),
    )


def _project_direction_2d(view, center_uv, task_dir_hint, table_plane):
    if task_dir_hint is None:
        return np.array([1.0, 0.0], dtype=float)
    vec = np.asarray(task_dir_hint, dtype=float)
    if vec.shape == (2,):
        n = float(np.linalg.norm(vec))
        return vec / n if n > 1e-8 else np.array([1.0, 0.0], dtype=float)
    if vec.shape != (3,) or np.linalg.norm(vec) < 1e-8:
        raise ValueError("task_dir_hint must be a nonzero 2D or 3D vector")
    vec = vec / np.linalg.norm(vec)
    try:
        base = ray_table_intersection(float(center_uv[0]), float(center_uv[1]), view, table_plane)
    except ValueError:
        base = view.T_world_from_cam_cv[:3, 3] + view.T_world_from_cam_cv[:3, 2] * 0.6
    u0, v0, z0 = project_3d_to_2d(base, view)
    u1, v1, z1 = project_3d_to_2d(base + 0.05 * vec, view)
    if z0 <= 1e-6 or z1 <= 1e-6:
        return np.array([1.0, 0.0], dtype=float)
    d2 = np.array([u1 - u0, v1 - v0], dtype=float)
    n = float(np.linalg.norm(d2))
    return d2 / n if n > 1e-6 else np.array([1.0, 0.0], dtype=float)


def _direction_words(dir_2d: np.ndarray) -> str:
    dx, dy = float(dir_2d[0]), float(dir_2d[1])
    if abs(dx) >= abs(dy):
        return "right" if dx >= 0 else "left"
    return "bottom" if dy >= 0 else "top"


def _obstacle_masks_from_parts(view, mask_shape, avoid_parts) -> list[np.ndarray]:
    masks = []
    h, w = mask_shape
    for part in avoid_parts or ():
        u, v, z = project_3d_to_2d(part.T[:3, 3], view)
        if z <= 1e-6 or not (0 <= u < w and 0 <= v < h):
            continue
        rad_m = max(0.015, 0.5 * float(part.scale.W))
        rad_px = max(5, int(round(rad_m * float(view.K[0, 0]) / z)))
        obs = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(obs, (int(round(u)), int(round(v))), rad_px, 1, -1)
        masks.append(obs.astype(bool))
    return masks


def primary_select(
    memory,
    key: str,
    archetype_name: str,
    client,
    vlm,
    view,
    mask: np.ndarray,
    *,
    cfg: dict | None = None,
    description: str = "",
    task_dir_hint=None,
    avoid_parts=(),
    extra_obstacles=(),
    table_plane=None,
    out: Path | None = None,
    log: dict | None = None,
):
    """Full-mask View-1 3-way routing (A: DINO, B: PCA fallback, C: full-mask SoM)."""
    cfg = cfg if cfg is not None else load_config()
    log = log if log is not None else {}
    entry, archetype = memory.lookup(key, archetype_name)
    n_anchors = 3 if archetype.needs_roll else 2
    mask_bool = np.asarray(mask, dtype=bool)
    basis = MaskPCA(mask_bool)
    table_plane = table_plane or (np.array([0.0, 0.0, 1.0]), -float(cfg["table_plane"]["z_m"]))
    dir_2d = (
        _project_direction_2d(view, basis.mean, task_dir_hint, table_plane)
        if task_dir_hint is not None
        else None
    )

    routes = []
    matches = []
    details = []
    for j in range(n_anchors):
        result = (
            client.dino_match(view.rgb, mask_bool, entry.anchors[j].dino_feats)
            if entry is not None
            else None
        )
        decision, stats = (
            route_metrics(result, view.rgb, mask_bool) if result is not None else ("C", {})
        )
        routes.append(decision)
        matches.append(result)
        details.append(
            dict(
                route=decision,
                **stats,
                peak=float(result["peak_score"]) if result is not None else None,
                spread_px=float(result["spatial_spread_px"]) if result is not None else None,
            )
        )
    log["primary"] = details

    points = None
    ids = None
    if "C" in routes:
        num_pts = int(cfg["thresholds"].get("som_num_candidates", 12))
        points = sample_mask_candidates(mask_bool, num_points=num_pts)
        log["som_candidates"] = points.tolist()
        log["som_span"] = candidate_span_metrics(mask_bool, points)
        arch_desc = cfg.get("archetypes", {}).get(archetype.name, {}).get("description", "")
        full_desc = description or arch_desc
        if dir_2d is not None and archetype.symmetry_type == "contour":
            full_desc = f"{full_desc} Task direction is toward the {_direction_words(dir_2d)} side of the image."
        som_path = (out / (key.replace("::", "_") + "_som.png")) if out is not None else None
        ids = vlm.select_som_anchors(
            view.rgb,
            mask_bool,
            points,
            groups=None,
            num_anchors=n_anchors,
            description=full_desc.strip(),
            view_index=0,
            out=som_path,
        )
        log["som_ids"] = ids

    obstacles = _obstacle_masks_from_parts(view, mask_bool.shape, avoid_parts) + [
        np.asarray(obs, dtype=bool) for obs in (extra_obstacles or ())
    ]
    weights = tuple(cfg["thresholds"].get("contour_weights", (0.5, 0.35, 0.15)))

    def reach(pts):
        return np.clip(
            1.0 - np.linalg.norm(pts - view.K[:2, 2], axis=1) / float(view.K[0, 0]), 0.05, 1.0
        )

    selected = []
    for j, (decision, match) in enumerate(zip(routes, matches, strict=True)):
        if decision == "C":
            pick = points[ids[j] - 1].astype(float)
        elif decision == "B":
            pick = basis.restore(entry.anchors[j].canonical_2d).astype(float)
        else:
            pick = np.asarray(match["uv"], dtype=float)
        seed = pick.copy()

        # Spec 3.3 #4: dynamic contour selection on continuous/symmetric parts.
        if j == 0 and archetype.symmetry_type == "contour" and (dir_2d is not None or obstacles):
            active_dir = dir_2d if dir_2d is not None else np.array([1.0, 0.0], dtype=float)
            contour_pts = _outer_contour_pixels(mask_bool)
            if decision == "A":
                candidates = np.asarray(match.get("high_score_coords") or [pick], dtype=float)
                if len(candidates) < 2:
                    candidates = contour_pts
            elif decision == "B":
                # Keep contour pixels within the part's canonical longitudinal band.
                c_proj = (contour_pts - basis.mean) @ basis.axes.T
                p_proj = (pick - basis.mean) @ basis.axes.T
                s_tol = max(6.0, 0.25 * float(basis.span[0]))
                near = np.abs(c_proj[:, 0] - p_proj[0]) <= s_tol
                candidates = contour_pts[near] if near.any() else contour_pts
            else:
                # Route C: keep VLM choice unless blocked by avoid_parts/obstacles; if blocked,
                # stay within the chosen part's longitudinal contour band rather than jumping away.
                blocked = any(
                    obs[int(round(pick[1])), int(round(pick[0]))]
                    for obs in obstacles
                    if 0 <= int(round(pick[1])) < obs.shape[0]
                    and 0 <= int(round(pick[0])) < obs.shape[1]
                )
                if blocked:
                    c_proj = (contour_pts - basis.mean) @ basis.axes.T
                    p_proj = (pick - basis.mean) @ basis.axes.T
                    s_tol = max(6.0, 0.25 * float(basis.span[0]))
                    near = np.abs(c_proj[:, 0] - p_proj[0]) <= s_tol
                    candidates = contour_pts[near] if near.any() else contour_pts
                else:
                    candidates = None
            if candidates is not None and len(candidates) >= 1:
                try:
                    idx, _ = contour_choice(
                        candidates, basis.mean, active_dir, obstacles, reach, weights=weights
                    )
                    pick = candidates[idx].astype(float)
                    log["contour_candidates"] = int(len(candidates))
                except ValueError:
                    # If obstacles cover the narrow high-score region, widen to full outer contour.
                    idx, _ = contour_choice(
                        contour_pts, basis.mean, active_dir, obstacles, reach, weights=weights
                    )
                    pick = contour_pts[idx].astype(float)
                    log["contour_candidates"] = int(len(contour_pts))

        details[j].update(seed_uv=seed.tolist(), uv=pick.tolist())
        selected.append(pick)
    return selected, routes, matches, basis, archetype


def save_match(out: Path, key: str, views, masks, pairs, heats):
    panels = [v.rgb[:, :, ::-1].copy() for v in views]
    for panel, mask in zip(panels, masks, strict=True):
        contours, _ = cv2.findContours(
            np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(panel, contours, -1, (90, 240, 100), 1)
    stem = key.replace("::", "_")
    for j, (pair, heat) in enumerate(zip(pairs, heats, strict=True)):
        color = [(0, 220, 255), (255, 200, 0), (220, 0, 255)][j]
        if len(pair.line) >= 2:
            cv2.polylines(
                panels[1], [pair.line.round().astype(np.int32)], False, color, 1, cv2.LINE_AA
            )
        xy = pair.samples.round().astype(int)
        values = np.uint8(np.clip((pair.scores - 0.25) * 340, 0, 255))
        panels[1][xy[:, 1], xy[:, 0]] = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)[:, 0]
        if heat is not None:
            overlay = cv2.applyColorMap(
                np.uint8(np.clip((heat - 0.25) * 340, 0, 255)), cv2.COLORMAP_TURBO
            )
            overlay[~np.asarray(masks[0], dtype=bool)] = panels[0][~np.asarray(masks[0], dtype=bool)] // 3
            cv2.imwrite(str(out / f"{stem}_p{j + 1}_dino.png"), overlay)
        for panel, uv in zip(panels, pair.pair, strict=True):
            x, y = np.rint(uv).astype(int)
            cv2.drawMarker(panel, (x, y), color, cv2.MARKER_CROSS, 9, 1)
            cv2.putText(
                panel,
                f"p{j + 1}",
                (x + 6, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
    cv2.imwrite(str(out / f"{stem}_matches.png"), np.hstack(panels))


def bind_part(
    memory,
    obj: str,
    part: str,
    archetype_name: str,
    client,
    vlm,
    views,
    masks,
    table_plane,
    *,
    cfg: dict | None = None,
    description: str = "",
    task_dir_hint=None,
    avoid_parts=(),
    extra_obstacles=(),
    out: Path | None = None,
    report: dict | None = None,
):
    """Bind one semantic part across calibrated stereo RGB views (0 VLM calls in view 2)."""
    cfg = cfg if cfg is not None else load_config()
    key = f"{obj}::{part}"
    log = report.setdefault("routing", {})[key] = {} if report is not None else {}
    selected, routes, matches, basis, archetype = primary_select(
        memory,
        key,
        archetype_name,
        client,
        vlm,
        views[0],
        masks[0],
        cfg=cfg,
        description=description,
        task_dir_hint=task_dir_hint,
        avoid_parts=avoid_parts,
        extra_obstacles=extra_obstacles,
        table_plane=table_plane,
        out=out,
        log=log,
    )
    entry, _ = memory.lookup(key, archetype_name)
    basis2 = MaskPCA(np.asarray(masks[1], dtype=bool))
    z_range = tuple(cfg["table_plane"]["epipolar_z_range_m"])
    num_samples = int(cfg["thresholds"].get("epipolar_num_samples", 512))
    min_angle = float(cfg["thresholds"].get("min_parallax_deg", 10.0))

    anchors = []
    pairs = []
    heats = []
    for j, (uv, decision) in enumerate(zip(selected, routes, strict=True)):
        use_canonical = decision == "B" and entry is not None
        canonical_uv2 = (
            basis2.restore(entry.anchors[j].canonical_2d) if use_canonical else None
        )
        pair = stereo_match(
            client,
            views,
            masks,
            uv,
            table_plane,
            z_range=z_range,
            num_samples=num_samples,
            canonical_uv2=canonical_uv2,
            use_canonical=use_canonical,
            min_angle_deg=min_angle,
        )
        pairs.append(pair)
        anchors.append(AnchorVisualSpec(pair.bank, basis.canonical(uv)))
        if out is not None:
            m = matches[j] or client.dino_match(views[0].rgb, masks[0], pair.bank[:1])
            heats.append(m["heatmap"])
        else:
            heats.append(None)

    log["stereo"] = [p.diagnostics for p in pairs]
    if out is not None:
        save_match(out, key, views, masks, pairs, heats)
    return pairs, PartMemoryEntry(key, archetype, anchors), routes
