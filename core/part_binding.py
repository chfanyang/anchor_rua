"""Bind semantic parts to a calibrated pair of RGB images. No task or simulator imports."""

import cv2
import numpy as np

from .part_memory import (
    AnchorVisualSpec,
    MaskPCA,
    PartMemoryEntry,
    contour_choice,
    pixels,
    route_metrics,
)
from .rgb_geometry import StereoFailure, stereo_match


def nearest(candidates, uv):
    return candidates[np.argmin(np.linalg.norm(candidates - uv, axis=1))]


def supported_region(region, mask, domain, snap_px=0.0):
    """Keep subpixel predictions when possible. Repair only an entirely empty arc."""
    region = np.asarray(region, float)
    area = mask if domain is None else mask & domain
    x, y = region.round().astype(int).T
    valid = (x >= 0) & (x < area.shape[1]) & (y >= 0) & (y < area.shape[0])
    valid[valid] &= area[y[valid], x[valid]]
    if valid.any():
        return region[valid], 0.0
    if domain is not None and 0 < snap_px <= 2:
        xy = pixels(area)
        if len(xy):
            # Preserve direction for the final contour ranking. Never dilate the mask.
            dist = np.linalg.norm(xy[:, None] - region[None], axis=-1).min(axis=1)
            if dist.min() <= snap_px:
                return xy[dist <= snap_px], float(dist.min())
    raise StereoFailure("No feasible support within anchor domain")


def proposals(mask, regions, domains=None):
    """Sample discrete marks on feasible centerline or contour arcs."""
    count = 10 // len(regions)
    points = []
    groups = []
    for j, region in enumerate(regions):
        xy = pixels(mask & domains[j][0] if domains else mask)
        group = []
        for p in np.asarray(region)[np.linspace(0, len(region) - 1, count).round().astype(int)]:
            for idx in np.argsort(np.linalg.norm(xy - p, axis=1)):
                dot = tuple(xy[idx].astype(int))
                if dot not in points:
                    points.append(dot)
                    group.append(len(points))
                    break
        groups.append(group)
    return np.array(points), groups


def primary_select(
    memory,
    key,
    prior,
    client,
    vlm,
    view,
    mask,
    regions,
    description,
    out,
    log,
    *,
    center=None,
    direction=None,
    obstacles=(),
    reach=None,
    domains=None,
    inconsistent=False,
    snap_support_px=0.0,
):
    """Match the main view. Geometric regions bound the refinement of noisy patch peaks."""
    entry, archetype = memory.lookup(key, prior)
    if len(regions) != (3 if archetype.needs_roll else 2):
        raise ValueError("Unexpected number of anchors")
    basis = MaskPCA(mask)
    routes = []
    matches = []
    details = []
    for j, region in enumerate(regions):
        domain = domains[j][0] if domains else None
        options = {"domain": domain} if domain is not None else {}
        result = (
            client.dino_match(view.rgb, mask, entry.anchors[j].dino_feats, **options) if entry else None
        )
        decision, stats = (
            route_metrics(result, view.rgb, mask, domain, inconsistent=inconsistent)
            if result
            else ("C", {})
        )
        routes.append(decision)
        matches.append(result)
        details.append(
            dict(
                route=decision,
                **stats,
                peak=result["peak_score"] if result else None,
                spread_px=result["spatial_spread_px"] if result else None,
            )
        )
    log["primary"] = details
    ids = None
    if "C" in routes:
        points, groups = proposals(mask, regions, domains)
        ids = vlm.select_som_anchors(
            view.rgb,
            mask,
            points,
            groups,
            description,
            view_index=0,
            out=out / (key.replace("::", "_") + "_som.png"),
        )
        log["som_ids"] = ids
    selected = []
    for j, (decision, match, region) in enumerate(zip(routes, matches, regions, strict=True)):
        if decision == "C":
            seed = points[ids[j] - 1]
        elif decision == "B":
            seed = basis.restore(entry.anchors[j].canonical_2d)
        else:
            seed = np.array(match["uv"])
        candidates, snapped = supported_region(
            region, mask, domains[j][0] if domains else None, snap_support_px
        )
        if snapped:
            details[j]["nearest_support_px"] = snapped
        if decision == "A":
            # Compare DINO only on the feasible part of the modelled support.
            x, y = candidates.round().astype(int).T
            value = match["heatmap"][y, x]
            candidates = candidates[value >= value.max() - 0.055]
        pick = nearest(candidates, seed)
        if j == 0 and archetype.symmetry_type == "contour":
            if center is None or direction is None:
                raise ValueError("Missing contour alignment")
            idx, _ = contour_choice(candidates, center, direction, obstacles, reach)
            pick = candidates[idx]
            log["contour_candidates"] = len(candidates)
        details[j].update(seed_uv=seed.tolist(), uv=pick.tolist())
        selected.append(pick)
    return selected, matches, basis, archetype


def save_match(out, key, views, masks, pairs, heats):
    panels = [v.rgb[:, :, ::-1].copy() for v in views]
    for panel, mask in zip(panels, masks, strict=True):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, (90, 240, 100), 1)
    stem = key.replace("::", "_")
    for j, (pair, heat) in enumerate(zip(pairs, heats, strict=True)):
        color = [(0, 220, 255), (255, 200, 0), (220, 0, 255)][j]
        cv2.polylines(panels[1], [pair.line.round().astype(np.int32)], False, color, 1, cv2.LINE_AA)
        xy = pair.samples.round().astype(int)
        values = np.uint8(np.clip((pair.scores - 0.25) * 340, 0, 255))
        panels[1][xy[:, 1], xy[:, 0]] = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)[:, 0]
        overlay = cv2.applyColorMap(np.uint8(np.clip((heat - 0.25) * 340, 0, 255)), cv2.COLORMAP_TURBO)
        overlay[~masks[0]] = panels[0][~masks[0]] // 3
        for panel, uv in zip(panels, pair.pair, strict=True):
            x, y = np.rint(uv).astype(int)
            cv2.drawMarker(panel, (x, y), color, cv2.MARKER_CROSS, 9, 1)
            cv2.putText(
                panel, f"p{j + 1}", (x + 6, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
            )
        cv2.imwrite(str(out / f"{stem}_p{j + 1}_dino.png"), overlay)
    cv2.imwrite(str(out / f"{stem}_matches.png"), np.hstack(panels))


def bind(
    memory,
    key,
    prior,
    client,
    vlm,
    views,
    masks,
    regions,
    description,
    table_z,
    support,
    out,
    report,
    **context,
):
    log = report.setdefault("routing", {})[key] = {}
    selected, matches, basis, archetype = primary_select(
        memory, key, prior, client, vlm, views[0], masks[0], regions, description, out, log, **context
    )
    anchors = []
    pairs = []
    heats = []
    for j, uv in enumerate(selected):
        domains = context.get("domains")
        pair = stereo_match(
            client,
            views,
            masks,
            uv,
            table_z,
            support(j, uv),
            sigma_px=0.95,
            domain=domains[j][1] if domains else None,
        )
        pairs.append(pair)
        anchors.append(AnchorVisualSpec(pair.bank, basis.canonical(uv)))
        match = matches[j] or client.dino_match(
            views[0].rgb, masks[0], pair.bank[:1], domain=domains[j][0] if domains else None
        )
        heats.append(match["heatmap"])
    log["stereo"] = [p.diagnostics for p in pairs]
    save_match(out, key, views, masks, pairs, heats)
    return pairs, PartMemoryEntry(key, archetype, anchors)
