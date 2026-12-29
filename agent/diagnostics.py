"""Projection overlays and local RGB observations."""

import cv2
import numpy as np

from ..core.rgb_geometry import project_3d_to_2d
from ..envs.robodojo_adapter import fingertip_offsets_tcp


def pixel(point, view):
    return np.array(project_3d_to_2d(point, view)[:2])


def mouth_center(view, predicted, radius=35, *, min_chroma=(11, 16)):
    """Gold interior of the neck. Require a real connected component near the estimate."""
    x, y = np.rint(predicted).astype(int)
    h, w = view.rgb.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None
    x0, y0 = max(0, x - radius), max(0, y - radius)
    patch = view.rgb[y0 : y + radius + 1, x0 : x + radius + 1].astype(float)
    if not patch.size:
        return None
    r, g, b = patch.transpose(2, 0, 1)
    mask = (g > 65) & (g - b > min_chroma[0]) & (r - b > min_chroma[1]) & (np.abs(r - g) < 19)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if 25 <= area <= 2500 and 0.45 <= w / h <= 5 and area >= 0.4 * w * h:
            candidates.append(centers[i] + [x0, y0])
    return min(
        (p for p in candidates if np.linalg.norm(p - predicted) <= radius),
        key=lambda p: np.linalg.norm(p - predicted),
        default=None,
    )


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
        for p, color in zip(frame.anchors, [(0, 255, 255), (255, 255, 0)]):
            point = uv((T @ np.linalg.inv(frame.T) @ np.r_[p, 1])[:3])
            if point:
                cv2.circle(image, point, 3, color, 1, cv2.LINE_AA)
        shift = (
            (-93, 22) if frame.part == "neck" else ((-66, -24) if frame.part == "rim" else (32, 18))
        )
        endpoint = tuple(np.add(origin, shift).astype(int))
        cv2.line(image, origin, endpoint, (210, 210, 210), 1, cv2.LINE_AA)
        label(frame.part, endpoint)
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


def archived_failure(folder, report, output):
    """Reconstruct legacy projections from saved RGB calibration and robot telemetry only."""
    import json
    from types import SimpleNamespace
    from ..core.types import CameraFrame
    from ..core.rgb_geometry import build_local_frame, triangulate_points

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
    note = ""
    if item:
        for part in ("rim", "center"):
            data = report["frames"][part]
            frame = SimpleNamespace(
                part=part, T=np.array(data["T"]), anchors=np.array(data["anchors"])
            )
            frames.append(
                (frame, frame.T if part == "center" else np.array(item["rim_from_encoders"]))
            )
    else:
        # No post-survey robot telemetry was stored for a rejected survey. The
        # left arm has not moved. Label its projected home reference explicitly.
        item = json.loads((folder.parent / "seed_0/report.json").read_text())["steps"][0]
        stereo = report["routing"]["bottle::neck"]["stereo"]
        wrist = camera("cam_right_wrist")
        points = [triangulate_points(list(zip([head, wrist], r["uv"])))[0] for r in stereo]
        frame = SimpleNamespace(part="neck", anchors=points, T=build_local_frame(*points))
        frames.append((frame, frame.T))
        for i, pt in enumerate(report["routing"]["bottle::rim"]["primary"], 1):
            xy = tuple(np.rint(pt["uv"]).astype(int))
            cv2.drawMarker(rgb, xy, (255, 90, 160), cv2.MARKER_CROSS, 12)
            cv2.putText(rgb, f"p{i}", (xy[0] - 6, xy[1] - 13), 0, 0.4, (255, 210, 20))
        note = "Rim candidates in pink / TCP tips use the unmoved left home reference"
    return overlay(
        output,
        head,
        frames,
        np.array(item["tcp"]),
        item["fingers_m"],
        "return" if has_motion else "survey",
        report["actions"],
        max(d["independent_error_px"] for d in report["openings"].values()),
        report["actions"] >= 400,
        note=note,
    )


def survey_failure(path, adapter, report):
    from types import SimpleNamespace
    from ..core.rgb_geometry import build_local_frame, triangulate_points

    cameras, poses = adapter.snapshot()
    head, wrist = cameras["cam_head"], cameras["cam_right_wrist"]
    frames = []
    for key, data in report.get("routing", {}).items():
        points = [
            triangulate_points(list(zip([head, wrist], row["uv"])))[0]
            for row in data.get("stereo", [])
        ]
        if len(points) == 2:
            frame = SimpleNamespace(
                part=key.split("::")[-1], anchors=points, T=build_local_frame(*points)
            )
            frames.append((frame, frame.T))
        else:
            for j, item in enumerate(data.get("primary", [])):
                if "uv" in item:
                    uv = tuple(np.rint(item["uv"]).astype(int))
                    cv2.drawMarker(head.rgb, uv, (255, 80, 0), cv2.MARKER_CROSS, 9)
                    cv2.putText(head.rgb, f"p{j + 1}", uv, 0, 0.45, (250, 220, 0))
    error = max(
        (
            d["independent_error_px"]
            for d in report.get("openings", {}).values()
            if "independent_error_px" in d
        ),
        default=None,
    )
    reason = (report.get("survey_attempts") or [{}])[-1].get("reason")
    overlay(
        path,
        head,
        frames,
        poses["left"],
        adapter.fingers("left"),
        "survey",
        adapter.action_count,
        error,
        adapter.action_count >= 400,
        note=reason
        or ("Partial observations only" if frames else "No triangulated frame available"),
    )
