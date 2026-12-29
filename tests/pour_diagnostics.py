"""RGB-only diagnostics for the X5 fixed-layout dry run."""

import cv2
import numpy as np

from ..core.rgb_geometry import project_3d_to_2d
from ..envs.robodojo_adapter import fingertip_offsets_tcp


from ..agent.diagnostics import draw, mouth_center, pixel


def check_keyframes(folder, report):
    """Reproject both encoder-dependent finger corners in saved calibrated views.

    Phase 1's silhouette detector is valid only for the fully open arm at home.
    Subsequent pixels are predictions for overlay review, without a visibility claim.
    """
    import json

    from ..core.types import CameraFrame
    from .test_01_reprojection import detect_tip

    data = {}
    wrist = {}
    # Fixed-layout RGB evidence only. Do not feed these pixels to control.
    # Measure blue pixels to the right of the receiving cup's marked edge.
    from .pour_pixels import EDGE

    edge_x, edge_y = EDGE[0]
    spill = {}
    radius = report["frames"]["rim"]["scale_m"]["L"] / 2
    for step in report["steps"]:
        label = step["label"]
        tcp = np.asarray(step["tcp"])
        offsets = fingertip_offsets_tcp(step["fingers_m"])
        tips = tcp[:3, 3] + offsets @ tcp[:3, :3].T
        data[label] = {}
        for name, suffix in (("cam_head", "_rgb.png"), ("cam_right_wrist", "_wrist_rgb.png")):
            calib = report["views"][name]
            extrinsic = calib["T"] if name == "cam_head" else step["wrist_T"]
            rgb = cv2.cvtColor(cv2.imread(str(folder / (label + suffix))), cv2.COLOR_BGR2RGB)
            cam = CameraFrame(name, rgb, np.array(calib["K"]), np.array(extrinsic))
            if name == "cam_head" and label in ("00_survey", "08_return"):
                region = rgb[edge_y - 30 : edge_y + 100, edge_x + 1 : edge_x + 150].astype(float)
                red, green, blue = region.transpose(2, 0, 1)
                spill[label] = int(np.count_nonzero((blue - red > 55) & (green - red > 35)))
            if name == "cam_right_wrist":
                rim = np.asarray(step["rim_from_encoders"])
                center = rim[:3, 3] + radius * rim[:3, 0]
                line = cam.T_world_from_cam_cv[:3, 3] - center
                elevation = np.degrees(
                    np.arcsin(np.clip(line @ rim[:3, 2] / np.linalg.norm(line), -1, 1))
                )
                pred = pixel(center, cam)
                candidate = mouth_center(cam, pred, 20)
                x, y = np.rint(pred).astype(int)
                patch = rgb[max(0, y - 10) : y + 11, max(0, x - 10) : x + 11].astype(float)
                # A grazing view cannot resolve the interior. Blue liquid also
                # biases the measured centroid when it obscures part of the disk.
                state = "visible"
                if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                    state = "outside_image"
                elif elevation < 8:
                    state = "grazing_view"
                elif np.sum(patch[:, :, 2] - patch[:, :, 0] > 55) > 20:
                    state = "liquid_occlusion"
                elif candidate is None:
                    state = "missing"
                wrist[label] = dict(
                    elevation_deg=float(elevation),
                    predicted_uv=pred.tolist(),
                    state=state,
                    error_px=float(np.linalg.norm(candidate - pred)) if state == "visible" else None,
                )
            data[label][name] = {}
            for link, tip in zip(("link7", "link8"), tips, strict=True):
                u, v, z = project_3d_to_2d(tip, cam)
                item = dict(
                    predicted_uv=[u, v],
                    in_view=z > 0 and 0 <= u < rgb.shape[1] and 0 <= v < rgb.shape[0],
                )
                if label == "00_survey" and name == "cam_head":
                    uv = detect_tip(rgb, True, "left", link)
                    item.update(measured_uv=uv.tolist(), error_px=float(np.linalg.norm(uv - [u, v])))
                data[label][name][link] = item
    (folder / "fingertips.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    checks = dict(
        wrist_mouth=wrist,
        blue_pixels_right_of_receiver=spill,
        max_initial_tip_error_px=max(tip["error_px"] for tip in data["00_survey"]["cam_head"].values()),
    )
    (folder / "visual_checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False))
