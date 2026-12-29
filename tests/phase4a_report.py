"""Derive all acceptance numbers from the completed episodes and archived native counters."""

import json
import re

import cv2
import numpy as np

from ..agent.offline_evolve import LIVE, BASE, initial_rows, read, save
from ..core.rgb_geometry import triangulate_points, project_3d_to_2d
from ..core.types import CameraFrame
from ..tasks.pour_motion import Appearance
from .phase4a_batch import hashes, audit_mounts, cli
from ..agent.runtime_patcher import validate_patch
from ..agent.vlm_client import strict_json


def fmt(x, decimals=2):
    return "—" if x is None else f"{x:.{decimals}f}"


def pct(x):
    return "—" if x is None else fmt(100 * x) + "%"


def yn(x):
    return "通过" if x else "失败"


def control_measure(folder, data, after=None):
    """Measure drift after the run without feeding any control-group correction back."""
    survey = sorted(folder.glob("survey_*"))[-1]

    def camera(name):
        cal = data["views"][name]
        bgr = cv2.imread(str(survey / f"{name}.png"))
        return CameraFrame(
            name, bgr[:, :, ::-1].copy(), np.array(cal["K"]), np.array(cal["T"])
        )

    head, wrist = [camera(n) for n in ("cam_head", "cam_right_wrist")]
    pair = data["routing"]["mug::center"]["stereo"][0]["uv"]
    point = triangulate_points(list(zip([head, wrist], pair)))[0]
    mask = cv2.imread(str(survey / "cup_cam_head_mask.png"), 0) > 0
    tracker = Appearance(head, mask, point)
    p = np.array(project_3d_to_2d(point, head)[:2])
    from dataclasses import replace

    path = (
        folder / "moved.png"
        if after is None
        else folder / "video_frames" / f"{data['disturbance_step'] + after:05d}.jpg"
    )
    img = cv2.imread(str(path))
    if img is None:
        return None
    o = tracker.locate(replace(head, rgb=img[:, :, ::-1].copy()), p)
    if o is None:
        return None
    if after is not None:
        return float(o[0] - p[0])
    cv2.arrowedLine(
        img,
        tuple(p.round().astype(int)),
        tuple(o.round().astype(int)),
        (0, 200, 255),
        2,
    )
    cv2.imwrite(str(folder / "posthoc.png"), img)
    return float(np.linalg.norm(o - p))


def verify_episodes(roots, config, winner):
    """Cross-check recorded native counters, launch plans and completed video streams."""
    audit = []
    for root in roots:
        batch = read(root / "batch.json")
        cards = [r["gpu"] for r in batch["rows"]]
        if 0 in cards or len(cards) != len(set(cards)):
            raise ValueError(f"Overlapping devices in {root.name}")
        for r in batch["rows"]:
            folder = root / (f"seed_{r['seed']}" if r["case"] == "gate" else r["case"])
            if (
                root in (winner, LIVE / "deployment", LIVE / "override_revision")
                and read(folder / "candidate.json") != config
            ):
                raise ValueError(f"Different candidate at {folder}")
            report = read(folder / "report.json")
            if (
                r["exit_code"] != 0
                or r["metrics"] != report["evaluation"]["end"]
                or r["task_success"] != r["metrics"]["task_success"]
                or r["vlm"] != report["vlm"]
                or r["vlm"]["mock"]
            ):
                raise ValueError(f"Invalid worker evidence at {folder}")
            count = int(
                cli(
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    str(folder / r["video"]),
                )
            )
            if count != report["video"]["frames"] or count != report["actions"] + 1:
                raise ValueError(f"Video/action sequence mismatch at {folder}")
            audit.append(
                dict(
                    path=str(folder.relative_to(LIVE)),
                    gpu=r["gpu"],
                    container=r["container"],
                    frames=count,
                    actions=r["steps"],
                    exit_code=r["exit_code"],
                    times=r["times"],
                )
            )
    save(LIVE / "workers.json", audit)
    return len(audit)


def summarize():
    audit_mounts(LIVE)
    frozen_hashes = read(LIVE / "frozen_manifest.json")
    revision = LIVE / "override_revision"
    revised = (revision / "batch.json").exists()
    deployed = hashes()
    changes = {
        k
        for k in frozen_hashes.keys() | deployed.keys()
        if frozen_hashes.get(k) != deployed.get(k)
    }
    if (
        not revised
        and changes
        or revised
        and (
            changes != {"agent/runtime_patcher.py"}
            or read(revision / "source_manifest.json") != deployed
        )
    ):
        raise RuntimeError("Frozen deployment changed")
    f = read(LIVE / "frozen.json")
    policy = f["config"]
    qdir = LIVE / f"round_{f['round']}"
    deploy = LIVE / "deployment"
    dirs = [deploy / "seed_0", *[qdir / f"seed_{i}" for i in range(1, 6)]]
    evidence = [read(d / "report.json") for d in dirs]
    results = [read(d / "result.json") for d in dirs]
    old = initial_rows()
    rounds = sorted(LIVE.glob("round_[1-5]"))
    if frozen_hashes != read(qdir / "source_manifest.json") or frozen_hashes != read(
        deploy / "source_manifest.json"
    ):
        raise RuntimeError("Mismatched qualification source")
    workers = verify_episodes(
        [*rounds, deploy] + ([revision] if revised else []), policy, qdir
    )
    cpu = (LIVE / "cpu.log").read_text()
    count = int(re.search(r"Ran (\d+) tests", cpu)[1])
    if not cpu.strip().endswith("OK"):
        raise ValueError("CPU suite did not finish cleanly")

    def link(d, file="episode.mp4", text="录像"):
        return f"[{text}]({(d / file).relative_to(LIVE)})"

    suffix = f"{len(policy['script'].splitlines())} 行，含函数声明"
    lines = [
        "# AnchorRUA · Step 4A 实测验收",
        "",
        "任务为 `pour_liquid_into_cup`，未运行 Step 4B。仅使用 RGB、相机标定与机器人自身状态。原生液体计数由测试外壳归档。",
        "",
        "## A　离线演化与五卡门控",
        "",
        f"使用 [Phase 3 已录制的原生基线](../phase3_live/{BASE.name}/summary.md) 和同批只读部件记忆。"
        "Seed 0 为独立复核，门控仅统计 Seeds 1–5。基线失败帧用于提出候选，因此这五个布局验证的是回归表现，不能据此估计全新布局泛化率。",
        "",
        "|轮次|Seed|阶段|分类|候选局部改动|实测耗时 s|证据|",
        "|---|---|---|---|---|---:|---|",
    ]
    calls = 0
    for d in rounds:
        a = read(d / "attribution.json")
        calls += a["calls"]["real"]
        for row in a["rows"]:
            p = row["proposal"]
            lines.append(
                f"|{d.name}|{row['seed']}|{row['evidence']['stage']}|{p['category']}|"
                f"`{json.dumps(p['patch'])}`|{fmt(row['response']['wall_s'])}|"
                f"{link(d, row['overlay'], '诊断图')} · {link(d, 'attribution.json', '原始 JSON')}|"
            )
    params = policy["settings"]
    slowest = max(results, key=lambda r: r["steps"])
    notes = read(LIVE / "run_notes.json") if (LIVE / "run_notes.json").exists() else {}
    lines += [
        "",
        f"离线有效归因共 {calls} 次本地 Qwen3.5-4B 推理。使用封闭的 JSON 候选集合解码。"
        + notes.get("offline", ""),
        "",
        "|轮次|原生成功|成功样本平均步数|成功样本最小余量|提交|并行耗时 s|记录|",
        "|---|---|---|---|---|---:|---|",
    ]
    for d in rounds:
        g = read(d / "gate.json")
        old_s, new_s = g["before"], g["after"]
        lines += [
            f"|{d.name}|{old_s['success']}/5 → {new_s['success']}/5|"
            f"{fmt(old_s['mean_steps'], 1)} → {fmt(new_s['mean_steps'], 1)}|"
            f"{old_s['min_margin']} → {new_s['min_margin']}|{yn(g['accepted'])}|"
            f"{fmt(read(d / 'batch.json')['elapsed_s'], 1)}|{link(d, 'gate.json', '门控')} · {link(d, 'batch.json', '批次')}|"
        ]
    lines += [
        "",
        f"冻结第 {f['round']} 轮，[完整脚本与参数](frozen.json) 共 {suffix}。"
        "门控要求成功数增加，或成功数持平且成功样本平均至少节省 10 步、最小余量不下降。"
        "轮廓带扩展仅用于原边界支持匹配失败的情况。三角化错误阈值保持 6 px。",
        "",
        f"原生通过从 {sum(x['task_success'] for x in old)}/6 提升至 {sum(x['task_success'] for x in evidence)}/6。"
        f"共 {len(rounds)} 轮，累计 {sum(read(d / 'batch.json')['elapsed_s'] for d in rounds):.1f} 秒仿真。"
        f"独立复核和 B、C 四个进程并行用时 {read(deploy / 'batch.json')['elapsed_s']:.1f} 秒，按容器最早启动至最晚退出计。",
        "",
        *notes.get("rounds", []),
        "",
        f"冻结的任务标量为高位预倾 {params['pretilt_deg']:g}°、回撤前间隙 {params['lip_clearance_mm']:g} mm、出水步长 {params['pour_step_deg']:g}°、"
        f"最大倾角 {params['max_deg']:g}°、停留 {params['hold_steps']} 步和回正步长 {params['return_step_deg']:g}°。"
        f"回撤距离和最终低位间隙仍由双视角 RGB 估计的局部尺寸确定。最紧的是 Seed {slowest['seed']}，距 400 步上限仅剩 {400 - slowest['steps']} 步。",
        "",
        "### 原生结果逐布局对照",
        "",
        "|Seed|GPU|原生结果|步数|余量|部署 VLM|开口误差 px|悬停 mm|入杯率变化|残留率|忽略率|证据|",
        "|---:|---:|---|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for i, (before, r, res, d) in enumerate(zip(old, evidence, results, dirs)):
        m = r["evaluation"]["end"]
        err = max(
            [x.get("independent_error_px", 0) for x in r.get("openings", {}).values()],
            default=None,
        )
        lines.append(
            f"|{i}|{res['gpu']}|{yn(before['task_success'])} → {yn(r['task_success'])}|"
            f"{before['steps']} → {m['step']}|{400 - m['step']}|{sum(r['vlm'].values())}|"
            f"{fmt(err, 3)}|{fmt(r.get('hover_xy_error_mm'))}|"
            f"{pct(before['metrics']['inside_ratio'])} → {pct(m['inside_ratio'])}|"
            f"{pct(m['residual_ratio'])}|{pct(m['ignored_ratio'])}|{link(d)} · {link(d, 'report.json', '轨迹')}|"
        )
    lines += [
        "",
        "开口误差取双视角施加极线约束前的最大独立误差。入杯率以有效倒出粒子为分母，Seed 4 基线没有完成抓取。"
        "上轮 Seed 0 为冷启动，调用 3 次真实 VLM，本轮六个布局均使用已写入的冻结记忆。",
        "",
        "## B　接收杯水平扰动",
        "",
        "|组别|GPU|平移 mm|漂移 px|重定位残差 px|悬停 XY mm|VLM|入杯|残留|忽略|步数|原生|证据|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    ctrl, drift, user = [
        read(deploy / key / "report.json") for key in ("control", "drift", "override")
    ]
    for key, r in [("control", ctrl), ("drift", drift)]:
        d = deploy / key
        m = r["evaluation"]["end"]
        err = (
            control_measure(d, r)
            if key == "control"
            else next(
                (
                    x["error_px"]
                    for x in r["events"]
                    if x["event_type"] == "DRIFT_DETECTED"
                ),
                None,
            )
        )
        relock = r.get("relocalizations", [{}])[-1].get("residual_px")
        lines.append(
            f"|{key}|{read(d / 'result.json')['gpu']}|{fmt(r.get('disturbance_mm'))}|{fmt(err)}|"
            f"{fmt(relock)}|{fmt(r.get('hover_xy_error_mm'))}|{sum(r['vlm'].values())}|"
            f"{pct(m['inside_ratio'])}|{pct(m['residual_ratio'])}|{pct(m['ignored_ratio'])}|"
            f"{m['step']}|{yn(m['task_success'])}|{link(d)} · {link(d, 'report.json', '记录')}|"
        )
    shift = next(
        (
            e.get("shift_mm")
            for e in drift["events"]
            if e["event_type"] == "DRIFT_DETECTED"
        ),
        None,
    )
    ctrl_later = control_measure(deploy / "control", ctrl, 8)
    drift_later = control_measure(deploy / "drift", drift, 8)
    lines += [
        "",
        "同一布局 Seed 0，抬升后仅由测试外壳移动接收杯。对照组漂移来自事后 RGB 回放，悬停误差相对旧目标。"
        "实验组悬停误差相对重新三角化的新目标。遮挡时跳过低置信度外观测量，用户队列继续轮询。"
        "漂移按外观匹配点与旧重投影点计算，重定位残差按该观测与新双视角三角化点的重投影计算。",
        "",
        f"第 {drift['disturbance_step']} 步抬升完成后注入平移。实验组在下一步中断，双视角 RGB 估计的三维位移为 {fmt(shift)} mm。"
        f"首帧杯身仍在晃动，事后用同一模板复核平移后第 8 帧，对照组横向位移为 {fmt(ctrl_later)} px，实验组为 {fmt(drift_later)} px。"
        "表中悬停偏差相对于各自的策略目标，未测量相对于仿真真值的误差。",
        "",
        "[对照洒水](deployment/control/pour.png) · [恢复后倾倒](deployment/drift/pour.png) · "
        "[对照组事后测量](deployment/control/posthoc.png) · [重定位前](deployment/drift/drift_before.png) · "
        "[重定位后](deployment/drift/drift_after.png) · [重定位匹配](deployment/drift/relock_1/mug_center_matches.png)",
        "",
        "## C　运行期语义热修",
        "",
    ]
    case_path = (revision if revised else deploy) / "override"
    if revised:
        lines += [
            f"初次插话在第 {user['actions']} 步失败。模型复述脚本，JSON 截断，校验器拒绝执行。"
            f"该次调用 {user['vlm']['real']} 次，[原始日志](deployment/override/report.json) · [失败录像](deployment/override/episode.mp4)。"
            "随后只调整了[运行期提示的排列与输出要求](revision/prompt.diff)，将只读代码与输出对象分开。"
            "另外用其他数值做过一次纯文本开发验证。复测沿用相同自然语言指令，每次事件均只发出一个请求，无请求重试、无模拟调用。"
            f"复测容器运行 {read(revision / 'batch.json')['elapsed_s']:.1f} 秒。",
            "",
        ]
        prior = user
        user = read(case_path / "report.json")
        if prior["events"][0]["user_text"] != user["events"][0]["user_text"]:
            raise ValueError("Different instructions")
    event = next(
        (x for x in user.get("events", []) if x["event_type"] == "USER_OVERRIDE"), {}
    )
    response = event.get("response", {})
    lines += [
        "> " + event.get("user_text", "—"),
        "",
        f"Seed 0 第 {user.get('injected_step')} 步，GPU {read(case_path / 'result.json')['gpu']}。"
        f"调用本地模型 {user['vlm']['real']} 次，推理 {fmt(response.get('inference_s'), 3)} s，往返 {fmt(response.get('wall_s'), 3)} s。",
        "",
        "```json",
        response.get("text", "—"),
        "```",
        "",
        "|实测指标|无补丁 Seed 0|语义热修|变化|",
        "|---|---:|---:|---:|",
    ]
    delta = {}
    for key, label in [
        ("safe_hover_mm", "高位悬停 mm"),
        ("low_gap_mm", "低位间隙 mm"),
        ("measured_step_deg", "平均倾倒步长 °"),
    ]:
        u, v = evidence[0].get(key), user.get(key)
        delta[key] = v - u if u is not None and v is not None else None
        lines.append(f"|{label}|{fmt(u, 3)}|{fmt(v, 3)}|{fmt(delta[key], 3)}|")
    m = user["evaluation"]["end"]
    lines += [
        "",
        f"原生{yn(m['task_success'])}，入杯 {pct(m['inside_ratio'])}，残留 {pct(m['residual_ratio'])}，"
        f"忽略 {pct(m['ignored_ratio'])}，共 {m['step']} 步。高度按刚体链与编码器估计，倾倒步长按相邻实际姿态计算。",
        "",
        f"{link(case_path)} · {link(case_path, 'report.json', '补丁及轨迹')} · {link(case_path, 'hover.png', '悬停') if (case_path / 'hover.png').is_file() else '未完成悬停'}",
        "",
        "## 检查与隔离",
        "",
        "- 抓取切换要求新部件已被观测且未持物，超过夹爪宽度时拒绝执行。避障用 TCP 路径与障碍物包围柱检查，受阻即停，不提供全臂绕行规划。",
        f"- [CPU 测试](cpu.log) 共 {count} 项全部通过，包含回放、双臂归位、宽度门限、避障和非法补丁测试。归位只做了 CPU 验证。",
        f"- [进程与录像核验](workers.json) 共 {workers} 个有效仿真容器，退出码均为 0。每段录像帧数均为原生动作数加初始帧。",
        *notes.get("host", []),
        "- GPU 0 常驻视觉与本地 Qwen，推理共用互斥锁。仿真按可用显存选卡，与已有服务器作业共享，每个并行组内使用不同物理卡。",
        "- [挂载核对](mounts.json) 覆盖 RoboDojo、Isaac、模型和资产，均只读。每个容器独立写入本批缓存和输出。"
        "[冻结校验](frozen_manifest.json) 覆盖策略源文件和本地记忆，首批部署前后摘要一致。"
        + (
            "[插话复测摘要](override_revision/source_manifest.json) 仅 agent/runtime_patcher.py 有差异，核心、脚本、任务标量、记忆未改。"
            if revised
            else ""
        ),
        "- 摄像头支架远程材质与瓶体嵌套刚体仍有原生警告，未改动共享资产。",
    ]
    checks = dict(
        A=f["gate"]["accepted"]
        and len(rounds) <= 5
        and len(policy["script"].splitlines()) <= 20
        and all(r["task_success"] and not sum(r["vlm"].values()) for r in evidence),
        B=not ctrl["task_success"]
        and drift["task_success"]
        and not ctrl.get("error")
        and not ctrl["events"]
        and ctrl["stage"] == "return"
        and ctrl["disturbance_step"] == drift["disturbance_step"]
        and (drift.get("relocalizations") or [{}])[-1].get("residual_px", 1000) <= 12
        and drift.get("hover_xy_error_mm", 1000) < 10
        and all(
            not sum(r["vlm"].values()) and 80 <= r["disturbance_mm"] <= 100
            for r in (ctrl, drift)
        )
        and any(
            e["event_type"] == "DRIFT_DETECTED" and e["error_px"] > 20
            for e in drift["events"]
        ),
        C=user["task_success"]
        and user["vlm"] == dict(real=1, mock=0)
        and response.get("model") == "Qwen3.5-4B"
        and validate_patch(strict_json(response["text"])) == event["patch"]
        and delta["safe_hover_mm"] is not None
        and abs(delta["safe_hover_mm"] - 25) < 3
        and delta["measured_step_deg"] is not None
        and delta["measured_step_deg"] < -0.04,
    )
    save(LIVE / "acceptance.json", dict(checks=checks, delta=delta, cpu_passed=count))
    lines.insert(2, " · ".join(f"**{k} {yn(v)}**" for k, v in checks.items()) + "\n")
    (LIVE / "summary.md").write_text("\n".join(lines) + "\n")
    print(checks, delta)


if __name__ == "__main__":
    summarize()
