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


def mask_chord(mask, uv, direction=(1.0, 0.0)):
    """Contiguous silhouette chord through an interior anchor."""
    d = np.asarray(direction, float)
    if np.linalg.norm(d) < 1e-6:
        raise ValueError("Degenerate chord")
    d = d / np.linalg.norm(d)
    h, w = mask.shape
    t = np.arange(0, np.hypot(h, w) + 2, 0.25)
    endpoints = []
    for sign in (-1, 1):
        xy = np.asarray(uv) + sign * t[:, None] * d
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


def circular_contour(view, mask):
    """Fit the upper silhouette of a level circular opening in a rectified plane.

    All horizontal planes induce the same normalized silhouette up to similarity.
    The arbitrary reference plane is one metre below the optical center.
    """
    import cv2
    from scipy.optimize import least_squares

    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    xs = np.where(mask.any(0))[0]
    ys = mask[:, xs].argmax(axis=0)
    sel = ys < y + 0.30 * h
    if sel.sum() < 6:
        raise StereoFailure("Insufficient upper silhouette")
    altitude = view.T_world_from_cam_cv[2, 3] - 1.0
    plane = ([0, 0, 1], -altitude)
    pts = np.asarray([ray_table_intersection(i, j, view, plane) for i, j in zip(xs[sel], ys[sel])])
    ctr = ray_table_intersection(x + w * 0.5, y + h * 0.2, view, plane)
    scale = project_3d_to_2d(ctr, view)[2] / view.K[0, 0]

    def err(a):
        return np.linalg.norm((pts[:, :2] - ctr[:2]) / scale - a[:2], axis=1) - a[2]

    result = least_squares(
        err,
        [0, 0, 0.42 * w],
        loss="soft_l1",
        f_scale=0.7,
        bounds=([-0.25 * w, -0.22 * h, 0.22 * w], [0.25 * w, 0.25 * h, 0.57 * w]),
    )
    center = ctr + scale * np.r_[result.x[:2], 0.0]
    uv = np.array(project_3d_to_2d(center, view)[:2])
    angles = np.linspace(0, np.pi * 2, 128, endpoint=False)
    ring = (
        center + result.x[2] * scale * np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    )
    contour = np.array([project_3d_to_2d(p, view)[:2] for p in ring])
    disk = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(disk, np.rint(contour).astype(np.int32), 1)
    disk = mask & disk.astype(bool)
    if not disk[tuple(uv.round().astype(int)[::-1])]:
        raise StereoFailure("Occluded opening center")
    return uv, disk, contour


def silhouette_height(view, mask, xyz, contour):
    """Backproject the top row with the fitted center-to-edge perspective correction."""
    uvz = project_3d_to_2d(xyz, view)
    edge = contour[np.argmin(contour[:, 1])]
    y, x = np.where(mask)
    top = [np.median(x[y == y.min()]), y.min()]
    # Remove the apparent rise of the back lip of a level opening.
    center_ray = np.asarray(top) + np.asarray(contour).mean(0) - edge
    ray = np.linalg.solve(view.K, [*center_ray, 1.0])
    T = view.T_world_from_cam_cv
    return float(T[2, 3] + uvz[2] * T[2, :3] @ ray)


def contour_domain(mask, center, disk=None, *, extra_px=0):
    """Visible annular support for boundary anchors including the far upper arc."""
    import cv2

    if disk is None:
        width = np.linalg.norm(np.diff(mask_chord(mask, center), axis=0))
        height = max(2.0, center[1] - np.where(mask)[0].min())
        disk = np.zeros(mask.shape, np.uint8)
        cv2.ellipse(
            disk,
            tuple(np.rint(center).astype(int)),
            (round(width / 2), round(height)),
            0,
            0,
            360,
            1,
            -1,
        )
    disk = np.asarray(disk, np.uint8)
    radius = max(2, round(0.2 * np.sqrt(disk.sum() / np.pi))) + extra_px
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return mask & (cv2.morphologyEx(disk, cv2.MORPH_GRADIENT, kernel) > 0)


def assess_opening(views, masks, initial, *, threshold_m=0.010, retry_contour=False):
    """Independently check a disk hypothesis against two upper silhouette fits."""
    try:
        measured, err, _ = triangulate_checked(list(zip(views, initial, strict=True)))
    except StereoFailure as failure:
        if not retry_contour or "reprojection error" not in str(failure):
            raise
        # Do not use rejected depths. Independently fit each upper silhouette
        # and require the replacement pair to clear the unchanged stereo gate.
        fits = [circular_contour(view, mask) for view, mask in zip(views, masks, strict=True)]
        fitted, fit_err, _ = triangulate_checked(
            [(v, f[0]) for v, f in zip(views, fits, strict=True)]
        )
        top = silhouette_height(views[0], masks[0], fitted, fits[0][2])
        if abs(top - fitted[2]) > threshold_m:
            raise StereoFailure("Reconstructed rim inconsistent with upper silhouette") from failure
        return fits, dict(
            rejected=str(failure),
            contour_z_m=float(fitted[2]),
            silhouette_z_m=top,
            contour_error_px=fit_err,
            realigned=True,
        )
    fits = [circular_contour(view, mask) for view, mask in zip(views, masks, strict=True)]
    fitted, fit_err, _ = triangulate_checked([(v, f[0]) for v, f in zip(views, fits, strict=True)])
    top = silhouette_height(views[0], masks[0], measured, fits[0][2])
    delta = max(top, fitted[2]) - measured[2]
    realign = bool(delta > threshold_m)
    diag = dict(
        initial_z_m=float(measured[2]),
        silhouette_z_m=top,
        contour_z_m=float(fitted[2]),
        initial_error_px=err,
        contour_error_px=fit_err,
        delta_mm=float(1000 * delta),
        realigned=realign,
    )
    return fits, diag


@dataclass
class StereoMatch:
    pair: tuple
    xyz: np.ndarray
    bank: np.ndarray
    line: np.ndarray
    samples: np.ndarray
    scores: np.ndarray
    diagnostics: dict


def stereo_match(client, views, masks, uv, table_z, support_uv=None, sigma_px=2.0, domain=None):
    """Score only the intersection of the 1D segment and the mask in camera two.

    A visible disk or a fitted support plane can disambiguate repeated appearances.
    Keep both the raw DINO maximum and the support-regularized match for auditing.
    """
    a, b = views
    line = sample_epipolar_segment(
        uv, a, b, ([0.0, 0.0, 1.0], -table_z), z_range=(0.0, 0.4), num_samples=2049
    )
    q = client.dino_features(a.rgb, masks[0], [uv])
    query_line = np.asarray(line).reshape(-1, 2)
    if domain is not None:
        x, y = query_line.round().astype(int).T
        query_line = query_line[(domain & masks[1])[y, x]]
    if not len(query_line):
        raise StereoFailure("Empty epipolar support")
    try:
        match = client.dino_match_epipolar(b.rgb, masks[1], q, query_line)
    except RuntimeError as exc:
        if "HTTP 422" not in str(exc):
            raise
        raise StereoFailure("No valid epipolar correspondence") from exc
    xy = np.array(match["samples"])
    cosine = np.array(match["scores"])
    score = cosine.copy()
    if support_uv is not None:
        distance = np.linalg.norm(xy - support_uv, axis=1)
        score -= 0.055 * (distance / sigma_px) ** 2
        if distance.min() > 8:
            raise StereoFailure(f"Stereo support mismatch {distance.min():.1f}px")
    i = int(score.argmax())
    pair = (uv, xy[i])
    xyz, error, parallax = triangulate_checked(list(zip(views, pair, strict=True)))
    bank = np.vstack([q, client.dino_features(b.rgb, masks[1], [xy[i]])])
    diag = dict(
        uv=np.asarray(pair).tolist(),
        raw_peak=match["peak_score"],
        chosen_score=float(cosine[i]),
        sample_count=len(xy),
        reprojection_px=error,
        angle_deg=parallax,
        support_distance_px=float(distance[i]) if support_uv is not None else None,
    )
    return StereoMatch(pair, xyz, bank, np.asarray(line), xy, cosine, diag)


def segment_scene(client, views, prompts, table_z, out, report):
    """Confirm instances in order. Reuse neither a full object nor a nested fragment."""
    confirmed = []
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
                raise StereoFailure("Missing segmentation candidates") from exc
            best, rows = rank_masks(proposals, known, band)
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
            diag = report.setdefault("segment", {})[stem] = dict(candidates=rows)
            if best is None:
                raise StereoFailure(f"No mutually exclusive candidate on {stem}")
            _, rank, result = best
            raw = result.pop("mask")
            diag.update(result, rank=rank)
            cv2.imwrite(str(out / (stem + "_mask.png")), raw.astype(np.uint8) * 255)
            masks.append(raw)
        confirmed.append(masks)
    return confirmed


def opening_support(
    client,
    views,
    masks,
    initial,
    table_z,
    out,
    log,
    *,
    fit_contour,
    contour_extra_px=0,
    retry_contour=False,
):
    """Resolve a stereo anchor using a compact interior or a silhouette-derived aperture."""
    centers = [i[0] for i in initial]
    disks = [i[1] for i in initial]
    realigned = False
    if fit_contour:
        fits, diag = assess_opening(views, masks, centers, retry_contour=retry_contour)
        log["height_check"] = diag
        realigned = diag["realigned"]
        if realigned:
            centers = [f[0] for f in fits]
            disks = [f[1] for f in fits]
    _, error, angle = triangulate_checked(list(zip(views, centers, strict=True)))
    edges = []
    cores = []
    for view, mask, center, disk in zip(views, masks, centers, disks, strict=True):
        edge = contour_domain(
            mask, center, disk if fit_contour else None, extra_px=contour_extra_px
        )
        edges.append(edge)
        cores.append(disk)
        img = view.rgb[:, :, ::-1].copy()
        img[edge] = (img[edge] * 0.45 + np.array([20, 136, 30])).astype(np.uint8)
        for pt, color in [(initial[len(edges) - 1][0], (0, 0, 255)), (center, (255, 255, 0))]:
            cv2.drawMarker(img, tuple(np.rint(pt).astype(int)), color, cv2.MARKER_CROSS, 10, 1)
        cv2.imwrite(str(out / f"{log['label']}_{view.name}_support.png"), img)
    top = stereo_match(
        client, views, masks, centers[0], table_z, centers[1], sigma_px=0.85, domain=cores[1]
    )
    log.update(
        independent_error_px=error, angle_deg=angle, match=top.diagnostics, z_m=float(top.xyz[2])
    )
    if fit_contour and log["height_check"]["contour_z_m"] - top.xyz[2] > 0.010:
        raise StereoFailure("Upper contour height inconsistent after stereo matching")
    return centers[0], disks[0], top, edges, cores, realigned


def upper_component(view, mask):
    """A color-relative region proposal. A smooth surface may include the entire body."""
    _, y, _, height = cv2.boundingRect(mask.astype(np.uint8))
    row = y + max(1, round(height * 0.12))
    xs = np.flatnonzero(mask[row])
    if not len(xs):
        raise StereoFailure("Missing upper component")
    image = view.rgb.astype(float)
    ref = np.median(image[row, xs], axis=0)
    within = mask & (np.linalg.norm(image - ref, axis=2) < 75.0)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(within.astype(np.uint8))
    hits = [i for i in range(1, n) if np.any(labels[row] == i) and stats[i, 4] > 10]
    if not hits:
        raise StereoFailure("No upper component")
    k = max(hits, key=lambda i: stats[i, 4])
    return centers[k], labels == k
