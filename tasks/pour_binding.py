"""Upright bottle, visible circular openings and an X5 left-arm pour."""

import cv2
import numpy as np

from ..core.part_binding import bind
from ..core.part_memory import Archetype, PartMemory
from ..core.primitives import PartObservations, PrimitiveExecutor
from ..core.rgb_geometry import (
    StereoFailure,
    mask_chord,
    opening_support,
    project_3d_to_2d,
    ray_table_intersection,
    segment_scene,
    upper_component,
)
from ..agent.diagnostics import pixel

# Table plane from the RGB survey calibration, never a scene/object pose.
TABLE_Z = 0.746
PRIORS = (
    Archetype("elongated_shaft", clear_margin_m=0.030),
    Archetype("thin_rim", symmetry_type="contour", standoff_widths=1.1, retreat_widths=1.17),
    Archetype("circular_opening"),
)
PROMPTS = ("bottle", "cup")


def survey_target(client, head):
    boxes = np.asarray([client.segment(head.rgb, p)["bbox"] for p in PROMPTS])
    return boxes.reshape(-1, 2).mean(0)


def opening(view, mask, neck):
    # Find the visible interior of the opening, excluding the handle and body.
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    r, g, b = view.rgb.astype(float).transpose(2, 0, 1)
    if not neck:
        return upper_component(view, mask)
    visible = (g > 65) & (g - b > 4) & (r - b > 4) & (abs(r - g) < 19)
    n, labels, stats, centers = cv2.connectedComponentsWithStats((mask & visible).astype(np.uint8))
    valid = [
        i
        for i in range(1, n)
        if centers[i, 1] < y + h * 0.16
        and stats[i, 4] > 20
        and stats[i, 4] > 0.36 * stats[i, 2] * stats[i, 3]
    ]
    if not valid:
        raise StereoFailure(f"No opening in {view.name}, neck={neck}")
    k = max(valid, key=lambda i: stats[i, 4])
    return centers[k], labels == k


def local_arc(center, rad, side, span):
    t = np.linspace(-span, span, 25)
    return center + side * rad * np.stack([np.cos(t), np.sin(t)], axis=1)


def strip(center, axis, half):
    return center + np.linspace(-half, half, 21)[:, None] * np.asarray(axis)


def bind_pour(
    adapter,
    views,
    client,
    vlm,
    root,
    out,
    report,
    *,
    contour_extra_px=0,
    snap_support_px=0.0,
    retry_contour=False,
    receiver_only=False,
):
    memory = PartMemory(root, PRIORS)
    head, wrist = views
    if receiver_only:
        (receiver,) = segment_scene(client, views, PROMPTS[1:], TABLE_Z, out, report)
        source = None
    else:
        source, receiver = segment_scene(client, views, PROMPTS, TABLE_Z, out, report)
    marks = {}
    pending = []
    report["table"] = dict(z_m=TABLE_Z, source="RGB plane calibration")
    for is_source, masks in ((True, source), (False, receiver)):
        if masks is None:
            continue
        label = "source" if is_source else "receiver"
        log = report.setdefault("openings", {})[label] = dict(label=label)
        initial = [
            opening(v, m, True) if is_source else upper_component(v, m)
            for v, m in zip(views, masks, strict=True)
        ]
        c, disk, top, edges, cores, realigned = opening_support(
            client,
            views,
            masks,
            initial,
            TABLE_Z,
            out,
            log,
            fit_contour=not is_source,
            contour_extra_px=contour_extra_px,
            retry_contour=retry_contour,
        )
        z = top.xyz[2]
        chord = mask_chord(masks[0] if is_source else disk, c)
        diameter_px = np.linalg.norm(chord[1] - chord[0])
        diameter = diameter_px * project_3d_to_2d(top.xyz, head)[2] / head.K[0, 0]
        radius = diameter_px * 0.45

        def plane(h, uv):
            xyz = ray_table_intersection(*uv, head, (np.array([0, 0, 1]), -h))
            return pixel(xyz, wrist)

        def measure(key, prior, regions, description, support, **context):
            pairs, entry = bind(
                memory,
                key,
                prior,
                client,
                vlm,
                views,
                masks,
                regions,
                description,
                TABLE_Z,
                support,
                out,
                report,
                snap_support_px=snap_support_px,
                **context,
            )
            pending.append(entry)
            return [p.pair for p in pairs]

        # Candidate supports are normalised to the *observed* silhouette.
        # Ends of a symmetric diameter must stay on the same level.
        center_region = strip(c, [1, 0], max(0.075 * diameter_px, 2))
        if is_source:
            grasp_z = z - 1.6 * diameter
            g = pixel(np.r_[top.xyz[:2], grasp_z], head)
            axis = (g - c) / np.linalg.norm(g - c)
            grasp = strip(g, axis, 0.11 * diameter_px)
            a, b = measure(
                "bottle::neck",
                "elongated_shaft",
                [grasp, center_region],
                "p1 in the middle of the graspable bottle neck, p2 at the opening center.",
                lambda j, uv: plane(z if j else grasp_z, uv),
            )
            # At a steep view angle a horizontal chord at contact may
            # include the far shoulder. Sample the unobstructed upper shaft.
            chords = [mask_chord(masks[0], c + t * (a[0] - c)) for t in np.linspace(0.28, 0.82, 11)]
            neck_chord = sorted(chords, key=lambda ch: np.linalg.norm(ch[1] - ch[0]))[2]
            marks["cup", "neck"] = PartObservations(a, b, neck_chord, top.pair, (0.0, 1.0, 0.0))
            # Projected horizontal diameter. Rank the task-facing arc against
            # the other mask and prefer points toward the reachable workspace.
            facing = local_arc(c, radius, 1, 0.19)
            opposite = local_arc(c, radius, -1, 0.19)

            def reach(points):
                return np.clip(
                    1 - np.linalg.norm(points - head.K[:2, 2], axis=1) / head.K[0, 0], 0, 1
                )

            a, b = measure(
                "bottle::rim",
                "thin_rim",
                [facing, opposite],
                "p1 on the right pouring lip, p2 directly opposite across the opening.",
                lambda j, uv: plane(z, uv),
                center=c,
                direction=np.array([1.0, 0.0]),
                obstacles=[receiver[0]],
                domains=[edges, edges],
                reach=reach,
            )
            marks["cup", "rim"] = PartObservations(a, b, chord, top.pair)
        else:
            a, b = measure(
                "mug::center",
                "circular_opening",
                [center_region, local_arc(c, radius, 1, 0.2)],
                "p1 at the center of the cup opening, p2 on its right lip.",
                lambda j, uv: plane(z, uv),
                domains=[cores, edges],
                inconsistent=realigned,
            )
            marks["bowl", "center"] = PartObservations(a, b, chord, top.pair)
    _, grip = memory.lookup("bottle::neck", "elongated_shaft")
    _, lip = memory.lookup("bottle::rim", "thin_rim")
    ex = PrimitiveExecutor(
        adapter,
        views,
        marks,
        table_z=TABLE_Z,
        clear_margin_m=grip.clear_margin_m,
        width_margin_m=grip.width_margin_m,
    )
    ex.receiver_mask = receiver[0]
    if receiver_only:
        ex.parts["cup", "rim"] = marks["bowl", "center"]
        return ex.frame("cup", "rim", "left"), receiver[0]
    neck = ex.frame("cup", "neck", "left")
    if neck.scale.W > ex.max_width:
        raise ValueError("INFEASIBLE_WIDTH")
    width = ex.frame("cup", "rim", "left").scale.W * 1000
    params = dict(
        gap_mm=float(np.clip(width * lip.standoff_widths, 31, 35)),
        backoff_mm=float(np.clip(width * lip.retreat_widths, 32, 35)),
        max_deg=132.0,
        hold_steps=42,
        pour_step_deg=1.0,
        pretilt_deg=75.0,
        transfer_clearance_mm=18.0,
    )
    report["parameters"] = params
    return ex, memory, pending
