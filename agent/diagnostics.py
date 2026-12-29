"""Task-agnostic RGB reprojection overlays and failure diagnostics."""

import cv2
import numpy as np

from ..core.rgb_geometry import build_local_frame, project_3d_to_2d, triangulate_points
from ..envs.robodojo_adapter import fingertip_offsets_tcp

_LABEL_SHIFTS = ((-90, 22), (-68, -24), (32, 18), (32, -24))


def pixel(point, view):
    return np.array(project_3d_to_2d(point, view)[:2])


def draw(out, name, view, frames, tcp, fingers, measured=None):
    image = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2BGR)

    def uv(p):
        a, b, z = project_3d_to_2d(p, view)
        if z <= 0.001 or not (0 <= a < image.shape[1] and 0 <= b < image.shape[0]):
            return None
        return round(a), round(b)

    def label(text, point):
        for color, width in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(
                image, text, point, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, width, cv2.LINE_AA
            )

    label(name, (12, 446))
    label("p1 yellow   p2 cyan   u/v/w RGB   tips +", (12, 467))
    for i, (frame, T) in enumerate(frames):
        origin = uv(T[:3, 3])
        if origin is None:
            continue
        for axis, color in zip(T[:3, :3].T, [(0, 0, 255), (0, 255, 0), (255, 100, 0)]):
            dest = uv(T[:3, 3] + 0.04 * axis)
            if dest:
                cv2.arrowedLine(image, origin, dest, color, 1, cv2.LINE_AA, tipLength=0.22)
        for p, color in zip(frame.anchors, [(0, 255, 255), (255, 255, 0), (255, 0, 255)]):
            point = uv((T @ np.linalg.inv(frame.T) @ np.r_[p, 1])[:3])
            if point:
                cv2.circle(image, point, 3, color, 1, cv2.LINE_AA)
        shift = _LABEL_SHIFTS[i % len(_LABEL_SHIFTS)]
        endpoint = tuple(np.add(origin, shift).astype(int))
        cv2.line(image, origin, endpoint, (210, 210, 210), 1, cv2.LINE_AA)
        label(f"{getattr(frame, 'obj', '')}:{frame.part}".lstrip(":"), endpoint)
    for offset in fingertip_offsets_tcp(fingers):
        p = uv(tcp[:3, :3] @ offset + tcp[:3, 3])
        if p:
            cv2.drawMarker(image, p, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    if measured is not None:
        cv2.circle(image, tuple(np.rint(measured).astype(int)), 8, (60, 255, 100), 1, cv2.LINE_AA)
    if out is None:
        return image
    if not cv2.imwrite(str(out / (name + ".png")), image):
        raise OSError(name)
    return image


def overlay(path, view, frames, tcp, fingers, stage, step, error, timeout, *, note=""):
    img = draw(None, stage, view, frames, tcp, fingers)
    err = "n/a" if error is None else f"{error:.2f}px"
    text = f"{stage}  step {step}  reproj {err}  timeout={timeout}"
    for i, row in enumerate((text, note)):
        if row:
            cv2.rectangle(img, (0, i * 22), (img.shape[1], (i + 1) * 22), (28, 25, 22), -1)
            cv2.putText(img, row, (8, 16 + i * 22), 0, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), img):
        raise IOError(path)
    return img[:, :, ::-1].copy()


def survey_failure(path, adapter, report, *, arm="left", obs_arm="right"):
    from types import SimpleNamespace

    cameras, poses = adapter.snapshot()
    head, wrist = cameras["cam_head"], cameras[f"cam_{obs_arm}_wrist"]
    frames = []
    for key, data in report.get("routing", {}).items():
        points = [
            triangulate_points(list(zip([head, wrist], row["uv"])))[0]
            for row in data.get("stereo", [])
        ]
        if len(points) >= 2:
            frame = SimpleNamespace(
                obj=key.split("::")[0],
                part=key.split("::")[-1],
                anchors=points,
                T=build_local_frame(*points[:2], p3=points[2] if len(points) > 2 else None),
            )
            frames.append((frame, frame.T))
        else:
            for j, item in enumerate(data.get("primary", [])):
                if "uv" in item:
                    uv = tuple(np.rint(item["uv"]).astype(int))
                    cv2.drawMarker(head.rgb, uv, (255, 80, 0), cv2.MARKER_CROSS, 9)
                    cv2.putText(head.rgb, f"p{j + 1}", uv, 0, 0.45, (250, 220, 0))
    errors = [
        row["reprojection_px"]
        for data in report.get("routing", {}).values()
        for row in data.get("stereo", [])
        if "reprojection_px" in row
    ]
    reason = (report.get("survey_attempts") or [{}])[-1].get("reason")
    overlay(
        path,
        head,
        frames,
        poses[arm],
        adapter.fingers(arm),
        "survey",
        adapter.action_count,
        max(errors, default=None),
        adapter.action_count >= 400,
        note=reason
        or ("Partial observations only" if frames else "No triangulated frame available"),
    )


def archived_failure(folder, report, output):
    """Reconstruct projections from saved RGB calibration and robot telemetry only."""
    from types import SimpleNamespace

    from ..core.types import CameraFrame

    calib = report["views"]
    has_motion = bool(report.get("steps"))
    item = report["steps"][-1] if has_motion else None
    name = item["label"] + "_rgb.png" if item else "cam_head.png"
    rgb = cv2.imread(str(folder / name))[:, :, ::-1].copy()

    def camera(key):
        row = calib[key]
        return CameraFrame(key, rgb, np.array(row["K"]), np.array(row["T"]))

    head = camera("cam_head")
    frames = []
    for part, data in report.get("frames", {}).items():
        frame = SimpleNamespace(
            part=part, T=np.array(data["T"]), anchors=np.array(data["anchors"])
        )
        frames.append((frame, frame.T))
    tcp = np.array(item["tcp"]) if item else np.eye(4)
    fingers = item["fingers_m"] if item else (0.044, 0.044)
    errors = [
        row["reprojection_px"]
        for data in report.get("routing", {}).values()
        for row in data.get("stereo", [])
        if "reprojection_px" in row
    ]
    return overlay(
        output,
        head,
        frames,
        tcp,
        fingers,
        "return" if has_motion else "survey",
        report.get("actions", 0),
        max(errors, default=None),
        report.get("actions", 0) >= 400,
    )
