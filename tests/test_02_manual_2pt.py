"""Live manual RGB calibration and dry run, pour_liquid_into_cup, layout 0."""

import argparse
import json
import traceback
from pathlib import Path

import cv2

from ..envs.headless import headless


def run(adapter, views, out, report, params):
    from dataclasses import replace

    import numpy as np

    from ..core.primitives import PrimitiveExecutor
    from ..core.rgb_geometry import triangulate_checked
    from .pour_diagnostics import mouth_center
    from .pour_pixels import FOOT, MARKS, MOUTH

    report.update(steps=[], servo=[], trajectory=[], status="running")
    foot, err, angle = triangulate_checked(list(zip(views, FOOT)))
    report["table"] = dict(z_m=float(foot[2]), angle_deg=angle, error_px=err)
    # The bottle can settle a few pixels away from the hand labels. Register
    # the bottle's 2D template to the same disk already used for visual servo.
    # Keep the original relative labels, receiver and table reference fixed.
    observed = [mouth_center(cam, uv) for cam, uv in zip(views, MOUTH, strict=True)]
    if any(point is None for point in observed):
        raise RuntimeError("Missing bottle mouth in the survey")
    _, residual, parallax = triangulate_checked(list(zip(views, observed, strict=True)))
    shift = np.subtract(observed, MOUTH)
    if np.max(np.linalg.norm(shift, axis=1)) > 15:
        raise RuntimeError("Bottle outside the seed-0 annotation window")
    report["survey_registration"] = dict(
        offset_px=shift.tolist(),
        mouth_px=np.asarray(observed).tolist(),
        reprojection_px=residual,
        angle_deg=parallax,
    )
    marks = dict(MARKS)
    for key, spec in MARKS.items():
        if key[0] == "cup":
            marks[key] = replace(
                spec,
                p1=spec.p1 + shift,
                p2=spec.p2 + shift,
                top=spec.top + shift,
                chord=spec.chord + shift[spec.width_view],
            )
    ex = PrimitiveExecutor(adapter, views, marks, table_z=foot[2], clear_margin_m=0.030)
    from .pour_execution import execute_pour

    execute_pour(adapter, ex, views, out, report, params)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--gap-mm", type=float, default=33.0)
    parser.add_argument("--backoff-mm", type=float, default=35.0)
    parser.add_argument("--max-deg", type=float, default=132.0)
    parser.add_argument("--hold-steps", type=int, default=42)
    parser.add_argument("--pour-step-deg", type=float, default=1.0)
    args = parser.parse_args()
    params = dict(
        gap_mm=args.gap_mm,
        backoff_mm=args.backoff_mm,
        max_deg=args.max_deg,
        hold_steps=args.hold_steps,
        pour_step_deg=args.pour_step_deg,
        pretilt_deg=75.0,
        transfer_clearance_mm=18.0,
    )
    if not (
        25 <= args.gap_mm <= 45
        and 15 <= args.backoff_mm <= 35
        and 115 <= args.max_deg <= 150
        and 1 <= args.hold_steps <= 80
        and 0.6 <= args.pour_step_deg <= 1.4
    ):
        parser.error("Parameters outside the seed-0 pour envelope")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report = dict(task="pour_liquid_into_cup", seed=0, seed_dir=0, status="failed")
    report["parameters"] = params
    with headless(report["task"], seed_dir=report["seed_dir"], local_ik=True) as adapter:
        try:
            adapter.reset(report["task"], report["seed"])

            def survey():
                views = adapter.capture_multi_view("right", target_uv=(275, 230))
                report["views"] = {}
                for view in views:
                    if not cv2.imwrite(str(out / f"{view.name}.png"), view.rgb[:, :, ::-1]):
                        raise OSError(view.name)
                    report["views"][view.name] = dict(
                        K=view.K.tolist(), T=view.T_world_from_cam_cv.tolist()
                    )
                report["tcp"] = {arm: adapter.get_ee_pose(arm).tolist() for arm in ("left", "right")}
                return views

            if args.capture_only:
                survey()
                report["status"] = "captured"
            else:
                from .pour_diagnostics import check_keyframes
                from .pour_eval import PourEvaluation

                audit = PourEvaluation(adapter.env)
                try:
                    with audit.listen():
                        views = survey()
                        run(adapter, views, out, report, params)
                finally:
                    report["evaluation"] = audit.finish()
                    report["task_success"] = report["evaluation"]["end"]["task_success"]
                    report["actions"] = report["evaluation"]["end"]["step"]
                    print("Native evaluation", report["evaluation"], flush=True)
                check_keyframes(out, report)
                report["status"] = (
                    "passed"
                    if report["task_success"] and all(report["dry_run_checks"].values())
                    else "failed"
                )
        except Exception:
            report["status"] = "failed"
            report["error"] = traceback.format_exc()
            try:
                for name, view in adapter.get_rgb_observations().items():
                    cv2.imwrite(str(out / f"failure_{name}.png"), view.rgb[:, :, ::-1])
            except Exception:
                report["capture_error"] = traceback.format_exc()
            print(report["error"], flush=True)
            raise
        finally:
            (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
