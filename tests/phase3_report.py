"""Verify and summarize a finished run from its measurements only."""

import json
import sys
from pathlib import Path


def fmt(x, percent=False):
    if x is None:
        return "—"
    return f"{x:.2%}" if percent else f"{x:.3f}"


def summarize(root):
    batch = json.loads((root / "batch.json").read_text())
    code = int((root / "container.exit").read_text())
    passed = batch["passed"] and code == 0
    body = [
        "# Phase 3 · RoboDojo 双视角倒水",
        "",
        "验收通过" if passed else "验收未通过",
        "",
        f"Isaac 进程 PID 为 {batch['isaac_pid']}，容器退出码为 {code}。详见 [批量结果](batch.json) 和 [Isaac 日志](isaac.log)。",
        "",
        "每组两位路由分别是 p1 和 p2，三组依次对应瓶颈、瓶口和接收杯口。VLM 列为真实调用次数和模拟调用次数。",
        "",
        "| seed | 路由 | VLM | 线上最大重投影 px | 独立双视图误差 px | 悬停 XY mm | 入杯 | 残留 | 忽略 | 步数 | 原生成功 |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    appendix = []
    fingerprints = []
    for row in batch["seeds"]:
        seed = row["seed"]
        sub = f"seed_{seed}"
        path = root / sub
        report = json.loads((path / "report.json").read_text())
        if report["pid"] != batch["isaac_pid"]:
            raise ValueError("PID mismatch")
        v = report["vlm_calls"]
        if seed > 0 and sum(v.values()) or report["view2_vlm_calls"]:
            raise ValueError("Unexpected VLM calls")
        if report.get("bank_written") and not report["task_success"]:
            raise ValueError("Invalid write")
        e = report.get("evaluation", {})
        end = e.get("end", {})
        routes = " / ".join("".join(x) for x in row["routes"].values())
        metrics = " | ".join(fmt(end.get(k + "_ratio"), True) for k in ["inside", "residual", "ignored"])
        maximum = max(row["independent_opening_error_px"], default=None)
        err = row["max_reprojection_px"]
        err = "—" if err is None else f"{err:.2e}"
        body.append(
            f"| [{seed}]({sub}/report.json) | {routes} | {v['real']} / {v['mock']} | {err} | {fmt(maximum)} | {fmt(row['hover_xy_error_mm'])} | {metrics} | {end.get('step', '—')} | {row['task_success']} |"
        )
        if row["status"] != "passed":
            error = report.get("error", "").strip().splitlines()
            appendix.extend(
                [
                    "",
                    f"### Seed {seed}",
                    "",
                    "中断原因为 " + (error[-1] if error else "原生信号或诊断未通过") + "。",
                ]
            )
            continue
        if not report["task_success"] or not e["rising_edges"] or len(row["routes"]) != 3:
            raise ValueError(sub)
        if seed == 0 and not report.get("bank_written"):
            raise ValueError("Missing memory commit")
        centers = tuple(tuple(item["match"]["uv"][0]) for item in report["openings"].values())
        fingerprints.append(centers)
        links = []
        for key in ("bottle_neck", "bottle_rim", "mug_center"):
            for item in ("matches", "p1_dino", "p2_dino"):
                image = f"{key}_{item}.png"
                if not (path / image).exists():
                    raise FileNotFoundError(image)
                if item == "matches":
                    links.append(f"[{key}]({sub}/{image})")
        if len(list(path.glob("*_mask.png"))) != 4:
            raise ValueError("Missing mask")
        links += [
            f"[{title}]({sub}/{name}.png)"
            for title, name in [
                ("悬停", "05_hover_cam_head"),
                ("低位倾倒", "06_pour_max_cam_right_wrist"),
                ("回正", "08_return_rgb"),
            ]
        ]
        appendix += ["", f"### Seed {seed}", "", " · ".join(links), ""]
        if "reset_attempts" in report:
            appendix.append(
                f"- 场景重置 {len(report['reset_attempts'])} 次，使用 {report['rgb_products']} 个 RGB 渲染目标。"
            )
        for step in e["rising_edges"]:
            vals = " / ".join(
                fmt(step.get(k + "_ratio"), True) for k in ["inside", "residual", "ignored"]
            )
            appendix.append(
                f"- 第 {step['step']} 步上升沿的入杯、残留和忽略比例为 {vals}。判定结果为 {step['predicate']}。"
            )
        for key, f in report["frames"].items():
            scale = f["scale_m"]
            dims = " × ".join(f"{1000 * scale[k]:.1f}" for k in "LWH")
            appendix.append(f"- {key} 的 L × W × H 为 {dims} mm。")
    if passed and (len(set(fingerprints)) != 6 or [r["seed"] for r in batch["seeds"]] != list(range(6))):
        raise ValueError("Expected six distinct survey layouts")
    body += [
        "",
        "线上误差由截断对极线上的匹配点三角化得到，天然接近零。独立误差取两路 RGB 分别定位瓶口与杯口后，未经对极约束的较大重投影误差。悬停偏差依据 TCP 编码器和刚体链计算。",
        "",
        "入杯比例使用已倒出粒子作为分母，残留比例使用有效粒子作为分母，忽略比例使用总粒子作为分母。每个 seed 目录有原始 RGB、掩码、热力图、匹配图和完整轨迹。",
    ] + appendix
    (root / "summary.md").write_text("\n".join(body) + "\n")
    print("\n".join(body[:16]))
    return passed


if __name__ == "__main__":
    sys.exit(0 if summarize(Path(sys.argv[1])) else 1)
