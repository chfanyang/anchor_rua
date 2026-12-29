"""Summarize a completed live Phase 2 run with only the host standard library."""

import csv
import json
import math
import shutil
import sys
from pathlib import Path


def write_summary(folder, report):
    rot = report["rotation"]
    hover = next(s for s in report["steps"] if s["label"] == "05_hover")
    visual = json.loads((folder / "visual_checks.json").read_text())
    blue = visual["blue_pixels_right_of_receiver"]
    errors = [
        item["error_px"]
        for label, item in visual["wrist_mouth"].items()
        if label.startswith("06_pour") and item["state"] == "visible"
    ]
    evaluation = report["evaluation"]
    params = report["parameters"]
    last = evaluation["end"]
    lowered = next((s for s in report["steps"] if s["label"] == "05_lowered"), None)
    reference_z = report["frames"]["center"]["T"][2][3]
    backoff = f"沿局部 +u 逆流回撤 {params['backoff_mm']:.0f} mm"
    pretilt = f"预倾 {params['pretilt_deg']:.0f}°"
    if lowered:
        clearance = 1000 * (lowered["rim_from_encoders"][2][3] - reference_z)
        sequence = f"{pretilt}，沿预倾前的 −w 降至杯口上方 {clearance:.1f} mm，{backoff}"
    else:
        sequence = f"{backoff}，{pretilt}"
    registration = report.get("survey_registration")
    survey_note = ""
    if registration:
        head, wrist = registration["offset_px"]
        survey_note = (
            f"瓶口中心相对于人工标注的二维平移在头相机为 ({head[0]:.2f}, {head[1]:.2f}) px，"
            f"在右腕相机为 ({wrist[0]:.2f}, {wrist[1]:.2f}) px。"
            f"双视图三角化残差为 {registration['reprojection_px']:.2f} px。"
        )

    def percentage(value):
        return f"{value:.2%}" if value is not None else "无分母"

    def metric_row(label, entry):
        return (
            f"| {label} | {entry['step']} | {percentage(entry['inside_ratio'])} | "
            f"{percentage(entry['residual_ratio'])} | {percentage(entry['ignored_ratio'])} | "
            f"{entry['task_success']} |"
        )

    rows = [
        "# Phase 2 · 固定布局原生倒水验收",
        "",
        f"RoboDojo `{report['task']}`，seed 为 {report['seed']}，试验目录 `{folder.name}`。"
        f"使用 {report['actions']} / {evaluation['step_limit']} 个动作。"
        f"原生任务成功信号为 `{str(report['task_success']).lower()}`。",
        f"头相机在接收杯口右侧检测到的蓝色像素在开始时为 {blue['00_survey']} 个，结束时为 {blue['08_return']} 个。",
        "",
        "| 高位对齐 | 低位准备 |",
        "|---|---|",
        "| ![高位](05_hover_cam_head.png) | ![低位](05_low_wrist_rgb.png) |",
        "| **倾倒** | **停留后** |",
        "| ![倾倒](06_pour_max_wrist_rgb.png) | ![停留后](07_poured_wrist_rgb.png) |",
        "",
        "## 原生判定",
        "",
        "| 时刻 | 动作步 | 已倒出部分入杯率 | 瓶内残留率 | 忽略率 | task_success |",
        "|---|---:|---:|---:|---:|---|",
        *[metric_row(f"上升沿 {i}", entry) for i, entry in enumerate(evaluation["rising_edges"], 1)],
        metric_row("动作结束", evaluation["end"]),
        "",
        f"共 {last['total_count']} 个粒子，忽略 {last['ignored_count']} 个。"
        f"有效粒子 {last['effective_total']} 个，其中瓶内残留 {last['residual_count']} 个，"
        f"倒出 {last['poured_count']} 个，入杯 {last['inside_count']} 个。",
        "",
        "原生阈值为入杯率 ≥ 97%，残留率 ≤ 15%，忽略率 ≤ 20%。初始直立也可能触发检查。"
        "入杯率以有效粒子减去残留粒子为分母。结束复核使用相同判定函数，不推进物理仿真。",
        "",
        "## 两段式动作",
        "",
        f"高位对齐时瓶口在接收杯口上方 {report['safe_hover_mm']:.1f} mm。"
        f"{sequence}，再沿预倾前的 −w 降到 {report['low_gap_mm']:.1f} mm。"
        f"相对杯口中心，出水前的口沿沿 +u 偏移 {report['local_offset_mm'][0]:.1f} mm。"
        f"从 65° 开始按每路点不超过 {params['pour_step_deg']}° 旋转，"
        f"目标倾角 {params['max_deg']}°，峰值估计 {rot['total_tilt_deg']:.2f}°，停留 {params['hold_steps']} 步。"
        "回程先收回到预倾角，再抬升、转回竖直方向。进入 30° 范围即可能触发原生终止。",
        "",
        survey_note,
        "",
        "| 部位 | L (mm) | W (mm) | H (mm) | p1 / p2 重投影误差 (px) | p1 / p2 视线夹角 (°) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, frame in report["frames"].items():
        dims = " | ".join(f"{1000 * frame['scale_m'][k]:.2f}" for k in ("L", "W", "H"))
        residuals = " / ".join(f"{x:.3f}" for x in frame["reprojection_px"])
        angles = " / ".join(f"{x:.1f}" for x in frame["angles_deg"])
        rows.append(f"| {key} | {dims} | {residuals} | {angles} |")
    rows.extend(
        [
            "",
            "L 为锚点间距，W 为人工截线估算的直径，H 为所在容器的高度。",
            "",
            f"- 悬停时口沿原点与接收杯中心的水平偏差为 {report['hover_xy_error_mm']:.2f} mm。"
            f"头相机实测瓶口中心与预测投影相差 {hover['cam_head']['error_px']:.2f} px。",
            f"- 低位绕 v 轴的相对转角为 {rot['measured_angle_deg']:.2f}°，共 {len(report['trajectory'])} 个采样点。"
            f"最小夹爪开度为 {rot['min_gap_mm']:.2f} mm。",
            f"- TCP 弧长为 {rot['tcp_arc_mm']:.2f} mm，理论值为 {rot['expected_arc_mm']:.2f} mm。"
            f"按实测 TCP 与夹持变换推算，口沿最大位移为 {rot['max_rim_drift_mm']:.2f} mm。",
            f"- 初始左手两个指尖在头相机中的最大重投影误差为 {visual['max_initial_tip_error_px']:.2f} px。",
            "",
            "刚体链假设夹持期间无滑移。口沿位移反映机器人轨迹的执行误差，无法独立证明容器无滑移或液体已进入接收杯。",
            "",
            "高位悬停时瓶口可能超出腕相机视野。悬停验收只用头相机。"
            "复查右腕图时剔除视角不足 8° 和液体遮挡的帧。",
            (
                f"倾倒时有 {len(errors)} 张可用腕部关键帧，瓶口中心的重投影误差为 {min(errors):.2f} 至 {max(errors):.2f} px。"
                if errors
                else "倾倒时缺少有效的腕部瓶口观测。"
            ),
            "",
            "![TCP 圆弧和口沿位移](trajectory.svg)",
            "",
            "[双视图标注](00_survey_cam_right_wrist.png) · [闭合](03_closed_cam_right_wrist.png) · "
            "[悬停](05_hover_cam_head.png) · [低位](05_low_cam_right_wrist.png) · [倾倒](06_pour_max_cam_right_wrist.png) · [返回原图](08_return_rgb.png)",
            "",
            "[原生判定](evaluation.json) · [逐点数据](trajectory.csv) · [指尖投影](fingertips.json) · [视觉复核](visual_checks.json) · [完整报告](report.json)",
        ]
    )
    (folder / "summary.md").write_text("\n".join(rows) + "\n")


def export(folder):
    report = json.loads((folder / "report.json").read_text())
    if report["status"] == "captured":
        print("Survey captured", folder)
        return
    if "evaluation" in report:
        (folder / "evaluation.json").write_text(
            json.dumps(report["evaluation"], indent=2, allow_nan=False)
        )
    if report["status"] != "passed" or not report.get("task_success"):
        failed = [k for k, v in report.get("dry_run_checks", {}).items() if not v]
        raise SystemExit(
            report.get(
                "error",
                f"task_success={report.get('task_success')}, "
                f"failed checks={failed}. See {folder}/report.json",
            )
        )
    trace = report["trajectory"]
    summary = report["rotation"]
    center = summary["center_m"]
    columns = ["sample", "angle_deg", "rim_drift_mm", "tcp_radius_mm", "finger_gap_mm"]
    points = ["tcp_m", "rim_from_tcp_m", "tcp_goal_m", "rim_goal_m"]
    with (folder / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns + [f"{p[:-2]}_{axis}_m" for p in points for axis in "xyz"])
        for t in trace:
            writer.writerow([t[k] for k in columns] + [v for p in points for v in t[p]])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 430" width="860" height="430">',
        '<rect width="860" height="430" fill="#fafbfd"/>',
        '<g font-family="sans-serif" font-size="13" fill="#1f344a">',
    ]

    def text(x, y, label, size=13):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{label}</text>')

    def line(x, y, X, Y):
        svg.append(f'<path d="M{x} {y}L{X} {Y}" stroke="#d1dce7"/>')

    def curve(coords, color):
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in coords[::4]:
            svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')

    text(32, 37, "Low pour   /   TCP motion and inferred rim position", 23)
    text(32, 63, "World X-Z relative to starting rim (mm)")
    text(466, 63, "Rim displacement from encoder-based chain (mm)")
    for i in range(-3, 4):
        x, y = 242 + i * 50, 220 - i * 50
        line(x, 70, x, 370)
        line(92, y, 392, y)
        text(x - 9, 390, str(i * 20))
        text(57, y + 4, str(i * 20))
    text(400, 390, "X")
    text(34, 82, "Z")
    for name, color in [("tcp_m", "#126ba5"), ("rim_from_tcp_m", "#d75218")]:
        curve(
            [
                (242 + (r[name][0] - center[0]) * 2500, 220 - (r[name][2] - center[2]) * 2500)
                for r in trace
            ],
            color,
        )
    scale = max(1, math.ceil(summary["max_rim_drift_mm"]))
    for i in range(6):
        y = 330 - 46 * i
        line(486, y, 818, y)
        text(450, y + 4, f"{scale * i / 5:.1f}")
    count = len(trace) - 1
    curve(
        [(486 + 332 * i / count, 330 - 230 * r["rim_drift_mm"] / scale) for i, r in enumerate(trace)],
        "#d75218",
    )
    for i in range(5):
        text(482 + 83 * i, 352, str(round(count * i / 4)))
    text(623, 375, "Sample")
    text(68, 416, f"TCP arc {summary['tcp_arc_mm']:.1f} mm (blue)")
    text(464, 416, f"Peak inferred rim drift {summary['max_rim_drift_mm']:.2f} mm (orange)")
    svg.append("</g></svg>")
    (folder / "trajectory.svg").write_text("\n".join(svg))
    write_summary(folder, report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                task_success=report["task_success"],
                rotation=summary,
                actions=report["actions"],
            ),
            indent=2,
        )
    )
    # Only publish the completed episode. Keep failed and capture-only runs separate.
    for path in folder.iterdir():
        if path.is_file() and (
            path.suffix == ".png"
            or path.name
            in {
                "trajectory.csv",
                "trajectory.svg",
                "summary.md",
                "visual_checks.json",
                "fingertips.json",
                "evaluation.json",
            }
        ):
            shutil.copy2(path, folder.parent / path.name)
    shutil.copy2(folder / "report.json", folder.parent / "report.json")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
