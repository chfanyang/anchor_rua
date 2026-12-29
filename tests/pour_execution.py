"""Common four-primitive pour sequence for measured stereo frames."""

import json
from dataclasses import asdict, replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..core.types import rotate, translate
from .pour_diagnostics import draw, mouth_center, pixel


def execute_pour(adapter, ex, views, out, report, params, *, observe_mouth=mouth_center):
    arm = "left"
    report.update(steps=[], servo=[], trajectory=[], status="running")
    neck = ex.frame("cup", "neck", arm)
    rim = ex.frame("cup", "rim", arm)
    bowl = ex.frame("bowl", "center", arm)
    report["frames"] = {
        p.part: dict(
            T=p.T.tolist(),
            anchors=p.anchors.tolist(),
            scale_m=asdict(p.scale) | {"H": p.scale.H},
            reprojection_px=p.reprojection_px,
            angles_deg=p.angles_deg,
        )
        for p in (neck, rim, bowl)
    }

    def mouth(T):
        # The pour pivot is on the leading edge. The visible disk center is half a diameter inward.
        return T[:3, 3] + T[:3, 0] * rim.scale.L * 0.5

    def tcp():
        return adapter.get_ee_pose(arm)

    def fingers():
        return adapter.fingers(arm)

    def current():
        return ex.current(rim, arm) if ex.chain.held(arm) else rim.T

    def save(label, measure=False):
        cameras, poses = adapter.snapshot()
        t = poses[arm]
        r = current()
        g = ex.current(neck, arm) if ex.chain.held(arm) else neck.T
        frames = [(neck, g), (rim, r), (bowl, bowl.T)]
        item = dict(
            label=label,
            action=int(adapter.env.take_action_cnt[0]),
            tcp=t.tolist(),
            rim_from_encoders=r.tolist(),
            fingers_m=fingers().tolist(),
        )
        item["wrist_T"] = cameras["cam_right_wrist"].T_world_from_cam_cv.tolist()
        for name in ["cam_head", "cam_right_wrist"]:
            view = cameras[name]
            predicted = pixel(mouth(r), view)
            seen = observe_mouth(view, predicted) if measure else None
            if measure:
                item[name] = dict(
                    predicted_uv=predicted.tolist(),
                    measured_uv=seen.tolist() if seen is not None else None,
                    error_px=float(np.linalg.norm(seen - predicted)) if seen is not None else None,
                )
            draw(out, label + "_" + name, view, frames, t, fingers(), seen)
            suffix = "_rgb.png" if name == "cam_head" else "_wrist_rgb.png"
            if not cv2.imwrite(str(out / (label + suffix)), view.rgb[:, :, ::-1]):
                raise OSError(label + suffix)
        report["steps"].append(item)
        print(label, item["fingers_m"], t[:3, 3], flush=True)
        (out / "progress.json").write_text(json.dumps(report, indent=2))
        return item

    def servo(src, dst, goal, arm):
        cam = adapter.get_rgb_observations()["cam_head"]
        pred = pixel(mouth(current()), cam)
        seen = observe_mouth(cam, pred)
        if seen is None or np.linalg.norm(seen - pred) > 15:
            if src == "ee":
                # If the hand occludes the top, use the static pre-approach survey.
                cam = views[0]
                seen = observe_mouth(cam, pred)
                if seen is None:
                    raise RuntimeError("Mouth missing from survey")
            else:
                return cam, pred, None
        if src == "ee":
            # In the approach, residual from the static rim shifts the grasp center.
            target = pixel(goal[:3, 3], cam) + (seen - pred)
            actual = pixel(tcp()[:3, 3], cam)
        else:
            target = pixel(mouth(goal), cam)
            actual = seen
        report["servo"].append(
            dict(
                part=dst.part,
                goal_uv=target.tolist(),
                measured_uv=actual.tolist(),
                residual_px=float(np.linalg.norm(target - actual)),
            )
        )
        return cam, target, actual

    ex.servo = servo

    def require(result):
        if not result.ok:
            save("failed")
            raise RuntimeError(result.error)

    save("00_survey", True)
    require(ex.grip("open", arm, neck))
    require(ex.align("ee", neck, arm=arm))
    save("01_approach", True)
    require(ex.drive("ee", neck, translate("w", -(neck.scale.h_top + ex.clear_margin)), arm))
    save("02_contact", True)
    require(ex.grip("close", arm, neck))
    report["T_rim_from_tcp"] = ex.chain.effector_from_tcp(arm, rim).tolist()
    save("03_closed", True)
    # Keep the observing wrist aimed at the receiver for the low pour.
    hover = rim.scale.H + params["transfer_clearance_mm"] / 1000
    require(ex.drive(rim, rim, translate("w", bowl.T[2, 3] + hover - current()[2, 3]), arm))
    save("04_lift", True)
    rel = np.eye(4)
    rel[:3, :3] = bowl.T[:3, :3].T @ rim.T[:3, :3]
    rel[:3, 3] = bowl.T[:3, :3].T @ np.array([0.0, 0.0, hover])
    require(ex.align(rim, bowl, rel, arm))
    verification = save("05_hover", True)
    aligned = current()
    report["hover_xy_error_mm"] = float(np.linalg.norm(aligned[:2, 3] - bowl.T[:2, 3]) * 1000)
    # Freeze the level rim basis before pitching. +u points back into the
    # bottle (against the stream), +w is the table normal.
    level = aligned.copy()
    up = neck.T[:3, 2]
    side = np.cross(up, level[:3, 0])
    side /= np.linalg.norm(side)
    level[:3, :3] = np.column_stack((np.cross(side, up), side, up))
    ref = replace(rim, obj="pour_reference", T=level)

    def height():
        return float((current()[:3, 3] - bowl.T[:3, 3]) @ up)

    def drive(axis, metres):
        require(ex.drive(rim, ref, translate(axis, metres), arm))

    def tilt(deg, step):
        ex.rotation_step = np.deg2rad(step)
        return ex.drive(rim, rim, rotate("v", np.deg2rad(deg)), arm)

    report["safe_hover_mm"] = height() * 1000
    # An upright descent would intersect the table. Tip while still dry, then
    # lower along the original vertical. Clear the table even at the far heel.
    pre = params["pretilt_deg"]
    require(tilt(-65, 3.0))
    require(tilt(-(pre - 65), params["pour_step_deg"]))
    save("05_pretilt")
    # Keep a little extra clearance over the receiving lip during retraction.
    drive("w", max(0.043, params["gap_mm"] / 1000) - height())
    save("05_lowered")
    drive("u", params["backoff_mm"] / 1000)
    drive("w", params["gap_mm"] / 1000 - height())
    save("05_low")
    origin = current()
    report["low_gap_mm"] = height() * 1000
    report["local_offset_mm"] = ((origin[:3, 3] - bowl.T[:3, 3]) @ level[:3, :3] * 1000).tolist()
    if not 25 <= report["low_gap_mm"] <= 45:
        raise RuntimeError("Outside low pour clearance")
    sweep = params["max_deg"] - pre
    initial_tcp = tcp()
    axis = origin[:3, 1]
    center = origin[:3, 3]

    def record(arm, src, goal, commanded_tcp):
        t = tcp()
        observed = ex.chain.world_effector(arm, rim, t)
        radius = float(np.linalg.norm(np.cross(t[:3, 3] - center, axis)))
        rot = Rotation.from_matrix(t[:3, :3] @ initial_tcp[:3, :3].T)
        report["trajectory"].append(
            dict(
                sample=len(report["trajectory"]),
                angle_deg=float(np.rad2deg(axis @ rot.as_rotvec())),
                rim_goal_m=goal[:3, 3].tolist(),
                tcp_goal_m=commanded_tcp[:3, 3].tolist(),
                tcp_m=t[:3, 3].tolist(),
                rim_from_tcp_m=observed[:3, 3].tolist(),
                rim_drift_mm=float(np.linalg.norm(observed[:3, 3] - center) * 1000),
                tcp_radius_mm=radius * 1000,
                finger_gap_mm=float(sum(fingers()) * 1000),
            )
        )
        i = len(report["trajectory"]) - 1
        if i in (10, 20, 30, 40, 50, 60, 70):
            save(f"06_pour_{i:02d}")

    record(arm, rim, origin, initial_tcp)
    ex.observer = record
    require(tilt(-sweep, params["pour_step_deg"]))
    ex.observer = None
    samples = report["trajectory"]
    positions = np.array([p["tcp_m"] for p in samples])
    radii = np.array([p["tcp_radius_mm"] for p in samples])
    report["rotation"] = dict(
        angle_deg=-sweep,
        total_tilt_deg=float(np.rad2deg(np.arccos(np.clip(current()[:3, 2] @ up, -1, 1)))),
        measured_angle_deg=samples[-1]["angle_deg"],
        axis_world=axis.tolist(),
        center_m=center.tolist(),
        expected_arc_mm=float(radii[0] * np.deg2rad(sweep)),
        max_rim_drift_mm=max(p["rim_drift_mm"] for p in samples),
        tcp_arc_mm=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum() * 1000),
        tcp_radius_range_mm=[float(radii.min()), float(radii.max())],
        min_gap_mm=min(p["finger_gap_mm"] for p in samples),
    )
    save("06_pour_max")
    adapter.command_joints(arm, adapter.joints(arm), steps=params["hold_steps"])
    save("07_poured")
    # Reverse the clearance sequence. The native evaluator may stop physics
    # immediately when the bottle crosses 30 degrees on the way back.
    require(tilt(sweep, 3.0))
    drive("w", hover - height())
    save("07_raised")
    result = tilt(pre - 28.0, 3.0)
    report["return_motion"] = asdict(result)
    save("08_return")
    rot = report["rotation"]
    hover_error = verification["cam_head"]["error_px"]
    report["dry_run_checks"] = dict(
        pivot=rot["max_rim_drift_mm"] < 5,
        grasp=rot["min_gap_mm"] > 5,
        arc=abs(rot["tcp_arc_mm"] - rot["expected_arc_mm"]) < 5,
        tilt=abs(rot["measured_angle_deg"] - rot["angle_deg"]) < 2,
        hover=report["hover_xy_error_mm"] < 12,
        visual=hover_error is not None and hover_error < 6,
    )
    report["dry_run_checks"]["low_gap"] = 25 <= report["low_gap_mm"] <= 45
