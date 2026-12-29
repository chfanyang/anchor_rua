"""Re-evaluate the original survey PNGs and binary masks on CPU, without loading a prototype bank."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.rgb_geometry import (
    assess_opening,
    contour_domain,
    epipolar_band,
    rank_masks,
    upper_component,
)
from ..core.types import CameraFrame


def read_survey(folder):
    report = json.loads((folder / "report.json").read_text())
    views = []
    for name, cal in report["views"].items():
        rgb = cv2.imread(str(folder / (name + ".png")))[:, :, ::-1].copy()
        views.append(CameraFrame(name, rgb, np.array(cal["K"]), np.array(cal["T"])))

    def masks(prompt):
        return [cv2.imread(str(folder / f"{prompt}_{v.name}_mask.png"), 0) > 0 for v in views]

    return report, views, masks("red_mug"), masks("bottle")


def panel(view, mask, label):
    img = view.rgb[:, :, ::-1].copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (90, 230, 100), 1)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 32), (22, 25, 35), -1)
    cv2.putText(img, label, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def save(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(path)


def replay(source, out):
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    for seed in range(6):
        report, views, masks, known = read_survey(source / f"seed_{seed}")
        band, _ = epipolar_band(views, masks[0], report["table"]["z_m"])
        best, rows = rank_masks(
            [dict(mask=masks[1], score=report["segment"]["red_mug_cam_right_wrist"]["score"])],
            [known[1]],
            band,
        )
        item = checks[seed] = dict(previous_candidate=rows[0])
        if seed == 5:
            left = panel(views[1], masks[1], "Original wrist proposal")
            right = panel(views[1], known[1], "Rejected proposal (red)   /   epipolar band (blue)")
            right[band] = (right[band] * 0.5 + np.array([120, 65, 0])).astype(np.uint8)
            right[masks[1]] = (right[masks[1]] * 0.3 + np.array([0, 0, 175])).astype(np.uint8)
            save(out / "seed_5_filter.png", np.hstack([left, right]))
            save(out / "seed_5_band.png", band.astype(np.uint8) * 255)
            if best is not None:
                raise ValueError("Previous mismatch was accepted")
            continue
        if best is None:
            raise ValueError("Unexpected mask exclusion")
        initial = [upper_component(v, m)[0] for v, m in zip(views, masks, strict=True)]
        fits, diag = assess_opening(views, masks, initial)
        item["height"] = diag
        if seed == 3:
            original = report["frames"]["center"]["T"][2][3]
            item["previous_control_z_m"] = original
            item["underestimate_mm"] = 1000 * (diag["contour_z_m"] - original)
            hover = next(s for s in report["steps"] if s["label"] == "05_hover")
            item["estimated_clearance_mm"] = 1000 * (
                hover["rim_from_encoders"][2][3]
                - report["frames"]["rim"]["scale_m"]["H"]
                - diag["contour_z_m"]
            )
            panels = []
            for i, (v, m, fit) in enumerate(zip(views, masks, fits, strict=True)):
                old = panel(v, m, "Original RGB anchor")
                new = panel(v, m, "Upper contour fit (cyan)   /   edge band (green)")
                edge = contour_domain(m, *fit[:2])
                new[edge] = (new[edge] * 0.4 + np.array([20, 130, 30])).astype(np.uint8)
                for img, uv, color in [
                    (old, report["openings"]["receiver"]["match"]["uv"][i], (10, 0, 240)),
                    (new, fit[0], (255, 255, 0)),
                ]:
                    cv2.drawMarker(img, tuple(np.rint(uv).astype(int)), color, cv2.MARKER_CROSS, 13, 2)
                panels.append(np.hstack((old, new)))
                save(out / f"seed_3_{v.name}_edge.png", edge.astype(np.uint8) * 255)
            save(out / "seed_3_height.png", np.vstack(panels))
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    failed = checks[3]
    gate = checks[5]["previous_candidate"]
    summary = f"""# Phase 3 · CPU 几何复核

数据取自 [{source.name}](../{source.name}/summary.md) 保存的双视角 RGB、相机标定、掩码及动作日志。此次没有执行新的模型推理、仿真或任务验收。

## Seed 3

[原定位与上轮廓拟合](seed_3_height.png) · [悬停](../{source.name}/seed_3/05_hover_wrist_rgb.png) · [第 190 步](../{source.name}/seed_3/05_pretilt_wrist_rgb.png) · [第 223 步](../{source.name}/seed_3/failed_wrist_rgb.png)

原控制目标高度为 {failed["previous_control_z_m"] * 1000:.1f} mm。上轮廓重新三角化得到 {failed["height"]["contour_z_m"] * 1000:.1f} mm，差值 {failed["underestimate_mm"]:.1f} mm。按编码器刚体链及瓶高估算，原悬停时瓶底相对接收口的垂直余量为 {failed["estimated_clearance_mm"]:.1f} mm。第 190 步画面已出现容器倾倒。第 223 步 TCP 偏差 1.98 mm 是后续跟踪失败，不能单独证明首次接触的时刻或部位。

上轮原生通过的 0、1、2、4 号布局均未触发 10 mm 高度修正门限。

## Seed 5

[错误候选与对极带](seed_5_filter.png) · [原图](../{source.name}/seed_5/cam_right_wrist.png)

旧候选在对极带中有 {gate["overlap_px"]} 个像素，与已确认物体的包含率为 {gate["containment"]:.2%}，新筛选已拒绝它。旧输出只保留了一个候选，能否找回正确目标和完成重拍仍需在线验证。

[六组已知掩码的筛选及高度数值](checks.json)
"""
    (out / "summary.md").write_text(summary)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.source, args.out)
