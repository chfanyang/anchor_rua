"""Phase 1. Run as python -m anchor_rua.tests.test_01_reprojection."""

import argparse
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ..core.rgb_geometry import project_3d_to_2d, triangulate_points
from ..core.types import ARMS
from ..envs.robodojo_adapter import CAMERAS, TIP_OFFSETS, decode_observation


def replay(path: Path):
    """Read only RGB, calibration and proprioception from a saved X5 observation."""
    with np.load(path, allow_pickle=False) as data:
        vision = {
            name: {
                key: data[f"vision__{name}__{suffix}"]
                for key, suffix in (
                    ("color", "color"),
                    ("intrinsic_matrix", "K"),
                    ("extrinsic_matrix", "E"),
                )
            }
            for name in CAMERAS
        }
        state = {f"{arm}_ee_pose": data[f"state__{arm}_ee_pose"] for arm in ARMS}
    return decode_observation({"vision": vision, "state": state})


def detect_tip(rgb, head, arm, link):
    """Independent RGB measurements for the stock X5 reset pose at 640x480.

    Search broad fixed windows for the top of each dark finger silhouette.
    Neither calibration nor projected pixels participate in this measurement.
    """
    if rgb.shape[:2] != (480, 640):
        raise ValueError("X5 reset landmark detector requires 640x480")
    if head:
        x = 60 if arm == "left" else 460
        x += 60 if link == "link8" else 0
        y, w, h = 212, 60, 58
    else:
        x = 65 if link == "link7" else 475
        y, w, h = 220, 100, 100
    gray = cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 55).astype(np.uint8))
    if count < 2:
        raise ValueError("No dark finger silhouette")
    label = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    top = stats[label, cv2.CC_STAT_TOP]
    if top == 0 or stats[label, cv2.CC_STAT_AREA] < 40:
        raise ValueError("Finger silhouette clipped or too small")
    row = np.flatnonzero(labels[top] == label)
    col = row[-1] if link == "link7" else row[0]
    return np.array([float(x + col), float(y + top)])


def _label(image, text, x, y):
    for color, weight in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.49, color, weight, cv2.LINE_AA)


def _draw_projection(image, frame, xyz):
    u, v, z = project_3d_to_2d(xyz, frame)
    visible = z > 0 and 0 <= u < image.shape[1] and 0 <= v < image.shape[0]
    if visible:
        cv2.drawMarker(image, (round(u), round(v)), (0, 0, 255), cv2.MARKER_CROSS, 19, 2)
    return {"uv": [u, v], "camera_z_m": z, "in_view": visible}


def evaluate(frames, poses, out: Path, source: dict):
    """Measure every landmark independently. Failed or missing measurements fail the run."""
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    report = {"source": source, "ee": {}, "markers": {}, "failures": errors}
    images = {}
    for name in CAMERAS:
        frame = frames[name]
        image = images[name] = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        _label(image, f"{source['mode']}   /   {name}", 14, 23)
        _label(image, "Red +  projected      Cyan ring  RGB measurement", 14, 46)
        report["ee"][name] = {}
        for i, arm in enumerate(ARMS):
            info = _draw_projection(image, frame, poses[arm][:3, 3])
            report["ee"][name][arm] = info
            if info["in_view"]:
                u, v = info["uv"]
                _label(image, f"{arm} EE", round(u) - 25, round(v) + 27)
            else:
                reason = "behind camera" if info["camera_z_m"] <= 0 else "outside image"
                _label(image, f"{arm} EE origin   /   {reason}", 14, 70 + 22 * i)

    pixel_errors, position_errors = [], []
    for arm in ARMS:
        R, t = poses[arm][:3, :3], poses[arm][:3, 3]
        for link, offset in TIP_OFFSETS.items():
            key = f"{arm}_{link}"
            views = []
            marker = {"measurements": {}, "offset_ee_m": offset.tolist()}
            report["markers"][key] = marker
            for name in ("cam_head", f"cam_{arm}_wrist"):
                image, frame = images[name], frames[name]
                info = _draw_projection(image, frame, t + R @ offset)
                marker["measurements"][name] = info
                if not info["in_view"]:
                    errors.append(f"{key} outside {name}")
                    continue
                try:
                    uv = detect_tip(frame.rgb, name == "cam_head", arm, link)
                except ValueError as exc:
                    errors.append(f"{key} {name}: {exc}")
                    continue
                cv2.circle(image, tuple(uv.astype(int)), 6, (255, 255, 0), 1, cv2.LINE_AA)
                error = float(np.linalg.norm(uv - info["uv"]))
                info.update(measured_uv=uv.tolist(), error_px=error)
                views.append((frame, tuple(uv)))
                pixel_errors.append(error)
                if error >= 3:
                    errors.append(f"{key} {name} reprojection {error:.3f} px >= 3 px")
            if len(views) != 2:
                continue
            try:
                tip, residual = triangulate_points(views)
            except ValueError as exc:
                errors.append(f"{key}: {exc}")
                continue
            recovered = tip - R @ offset
            delta = float(np.linalg.norm(recovered - t) * 1000)
            marker.update(
                recovered_ee_m=recovered.tolist(),
                reference_ee_m=t.tolist(),
                mean_triangulation_residual_px=residual,
                ee_error_mm=delta,
            )
            position_errors.append(delta)
            if delta >= 5:
                errors.append(f"{key} EE error {delta:.3f} mm >= 5 mm")

    report.update(
        max_reprojection_px=max(pixel_errors, default=None),
        max_ee_error_mm=max(position_errors, default=None),
        measurements=len(pixel_errors),
        reconstructions=len(position_errors),
        passed=not errors and len(pixel_errors) == 8 and len(position_errors) == 4,
    )
    report["phase1_accepted"] = source["mode"] == "live" and report["passed"]
    for name, image in images.items():
        if not cv2.imwrite(str(out / f"{name}.png"), image):
            raise OSError(f"Cannot write {name}.png")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


@unittest.skipUnless(os.getenv("ANCHOR_RUA_REPLAY"), "set ANCHOR_RUA_REPLAY to an X5 RGB observation")
class ReprojectionTests(unittest.TestCase):
    def setUp(self):
        self.frames, self.poses = replay(Path(os.environ["ANCHOR_RUA_REPLAY"]))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def measure(self):
        return evaluate(self.frames, self.poses, self.out, {"mode": "replay"})

    def test_replay_metrics(self):
        report = self.measure()
        self.assertTrue(report["passed"], report["failures"])
        self.assertFalse(report["phase1_accepted"])
        self.assertEqual(report["measurements"], 8)
        self.assertEqual(report["reconstructions"], 4)
        for name in CAMERAS:
            self.assertTrue((self.out / f"{name}.png").is_file())

    def test_bad_wrist_extrinsic_fails(self):
        wrist = self.frames["cam_left_wrist"]
        shifted = wrist.T_world_from_cam_cv.copy()
        shifted[0, 3] += 0.005
        self.frames[wrist.name] = replace(wrist, T_world_from_cam_cv=shifted)
        report = self.measure()
        self.assertFalse(report["passed"])
        self.assertGreater(report["max_reprojection_px"], 3)

    def test_missing_measurements_fail(self):
        wrist = self.frames["cam_right_wrist"]
        self.frames[wrist.name] = replace(wrist, rgb=np.zeros_like(wrist.rgb))
        report = self.measure()
        self.assertFalse(report["passed"])
        self.assertEqual(report["reconstructions"], 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Read an existing observation instead of resetting Isaac"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task", default="pour_liquid_into_cup")
    parser.add_argument("--seed-dir", type=int, default=0, help="RoboDojo evaluation seed directory")
    parser.add_argument(
        "--seed", type=int, default=0, help="Layout index within the selected seed directory"
    )
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    mode = "replay" if args.replay else "live"
    out = (args.out or Path("anchor_rua/artifacts") / f"phase1_{mode}").resolve()
    if args.replay:
        source = dict(mode=mode, file=args.replay.name)
        frames, poses = replay(args.replay)
        report = evaluate(frames, poses, out, source)
    else:
        from ..envs.headless import headless

        source = dict(mode=mode, task=args.task, seed_dir=args.seed_dir, seed=args.seed)
        with headless(
            args.task, seed_dir=args.seed_dir, device=args.device, observation_only=True
        ) as adapter:
            adapter.reset(args.task, args.seed)
            frames, poses = adapter.calibration_snapshot()
            report = evaluate(frames, poses, out, source)
    print(json.dumps({k: v for k, v in report.items() if k not in ("ee", "markers")}, indent=2))
    print(f"Diagnostics: {out}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
