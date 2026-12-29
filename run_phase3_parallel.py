"""Strict one-vision-GPU plus five-simulation-GPU qualification run."""

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts/phase3_live"
SOCK = Path(os.getenv("ANCHOR_SOCKET_DIR", f"/tmp/anchor-rua-vision-{os.getuid()}")) / "vision.sock"
SERVICE = f"anchor-vision-{os.getuid()}"


def docker_seconds(stamp):
    # Python 3.8–3.10 require either 3 or 6 fractional digits.
    main, _, fraction = stamp.rstrip("Z").partition(".")
    return datetime.fromisoformat(main + "." + fraction.ljust(6, "0")[:6] + "+00:00").timestamp()


def cli(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def inventory():
    rows = cli(
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    apps = cli(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    )
    cards = {}
    for line in rows.splitlines():
        index, uuid, used, total, util = [s.strip() for s in line.split(",")]
        cards[int(index)] = dict(uuid=uuid, used=int(used), total=int(total), util=int(util), pids={})
    for line in apps.splitlines():
        uuid, pid, used = [s.strip() for s in line.split(",")]
        for card in cards.values():
            if card["uuid"] == uuid:
                card["pids"][int(pid)] = int(used)
    return cards


def free(card):
    return not card["pids"] and card["used"] <= 128 and card["util"] == 0


def shared_plan(cards, exclude=()):
    # Separate devices within this batch. Existing workloads retain their allocations.
    ordered = sorted(
        (i for i, c in cards.items() if i not in exclude and c["total"] - c["used"] >= 20 * 1024),
        key=lambda i: (cards[i]["used"], cards[i]["util"]),
    )
    if exclude:
        return ordered[:5]
    if len(ordered) < 6:
        return None
    vision = next(i for i in ordered if i != 5)
    return vision, [i for i in ordered if i != vision][:5]


def allocation(cards, own_pid=None):
    available = [i for i, c in cards.items() if free(c)]
    lonely = [
        i
        for i, c in cards.items()
        if set(c["pids"]) == {own_pid} and c["used"] - c["pids"][own_pid] <= 256
    ]
    if len(available) < 5 or not lonely and len(available) < 6:
        return None
    vision = lonely[0] if lonely else 4 if 4 in available else available[0]
    workers = sorted((i for i in available if i != vision), key=lambda i: (i != 5, i))[:5]
    return vision, workers


def resident():
    state = subprocess.run(["docker", "inspect", SERVICE], capture_output=True, text=True)
    if state.returncode:
        return None
    info = json.loads(state.stdout)[0]
    if not any(
        m["Source"] == str(HERE) and m["Destination"] == "/code/anchor_rua" for m in info["Mounts"]
    ):
        raise RuntimeError("Unexpected owner of vision container name")
    return info["State"]["Pid"] or None


def check_vision(index, cards, shared=False):
    pid = resident()
    if shared:
        if not pid or pid not in cards[index]["pids"]:
            raise RuntimeError("Missing vision process")
        return
    if (
        not pid
        or set(cards[index]["pids"]) != {pid}
        or cards[index]["used"] - cards[index]["pids"][pid] > 256
    ):
        raise RuntimeError("Vision GPU lost exclusivity")


def demand_free(indices, shared=False):
    now = inventory()
    if shared:
        if not all(now[i]["total"] - now[i]["used"] >= 20 * 1024 for i in indices):
            raise RuntimeError("Insufficient GPU memory before launch")
        return now
    if not all(free(now[i]) for i in indices):
        raise RuntimeError("Simulation GPU occupied, launch paused")
    return now


def prepare(vision, old, shared=False):
    if old:
        if old != resident():
            raise RuntimeError("Vision service changed")
        cli("docker", "stop", SERVICE)
    demand_free([vision], shared)
    cli("bash", str(HERE / "run_vision.sh"), str(vision))
    for _ in range(240):
        conn = http.client.HTTPConnection("localhost", timeout=2)
        try:
            conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.sock.settimeout(2)
            conn.sock.connect(str(SOCK))
            conn.request("POST", "/health", "{}")
            state = json.loads(conn.getresponse().read())
            if state.get("api_version") == 2:
                check_vision(vision, inventory(), shared)
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(1)
    raise RuntimeError("Vision service not ready")


def encode(out, meta):
    video = out / "episode.mp4"
    cli(
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-framerate",
        str(meta["fps"]),
        "-i",
        str(out / "video_frames/%05d.jpg"),
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    )
    frames = int(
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
            str(video),
        )
    )
    if frames != meta["frames"]:
        raise RuntimeError("Video frame count mismatch")
    return video.name


def worker(root, seed, gpu, vision, shared=False):
    started = time.monotonic()
    out = root / f"seed_{seed}"
    out.mkdir()
    row = dict(seed=seed, gpu=gpu, status="failed", exit_code=None)
    name = f"anchor-p3-{os.getuid()}-{root.name}-{seed}"
    tmp = Path(tempfile.mkdtemp(prefix=f"anchor-{root.name}-s{seed}-"))
    row["runtime"] = str(tmp)
    try:
        cards = demand_free([gpu], shared)
        check_vision(vision, cards, shared)
        cid = cli(
            "bash",
            str(HERE / "run_phase3_worker.sh"),
            root.name,
            str(seed),
            str(gpu),
            cards[gpu]["uuid"],
            env={**os.environ, "TMPDIR": str(tmp), "CUDA_VISIBLE_DEVICES": cards[gpu]["uuid"]},
        )
        row["container"] = cid
        print("RUNNING", seed, gpu, name, flush=True)
        (out / "launch.json").write_text(json.dumps(row, indent=2))
        return finish_worker(out, row, name)
    except Exception as exc:
        row.update(status="failed", error=str(exc), elapsed_s=round(time.monotonic() - started, 2))
        (out / "result.json").write_text(json.dumps(row, indent=2))
        return row


def finish_worker(out, row, name):
    seed = row["seed"]
    try:
        code = int(cli("docker", "wait", name))
        row["exit_code"] = code
        (out / "container.exit").write_text(str(code) + "\n")
        with (out / "isaac.log").open("w") as f:
            subprocess.run(["docker", "logs", name], stdout=f, stderr=subprocess.STDOUT, check=True)
        if (out / "worker.json").exists():
            row.update(json.loads((out / "worker.json").read_text()))
        report = json.loads((out / "report.json").read_text())
        row["error"] = report.get("error", "").strip().splitlines()[-1] if report.get("error") else None
        row["observations"] = len(report.get("survey_attempts", []))
        row["z_m"] = report.get("openings", {}).get("receiver", {}).get("z_m")
        if (out / "episode.mp4").exists():
            row["video"] = "episode.mp4"
        elif "video" in report:
            row["video"] = encode(out, report["video"])
        if (
            code
            or not row.get("video")
            or not row.get("task_success")
            or len(row.get("routes", {})) != 3
        ):
            row["status"] = "failed"
        if seed and (sum(row["vlm"].values()) or report.get("bank_written")):
            raise RuntimeError("Warm policy violation")
        if seed == 0 and (
            not report.get("bank_written") or not row["vlm"]["real"] or row["vlm"]["mock"]
        ):
            raise RuntimeError("Cold start did not commit real prototypes")
    except Exception as exc:
        row.update(status="failed", error=str(exc))
    fields = cli(
        "docker",
        "inspect",
        "--format",
        "{{.State.StartedAt}} {{.State.FinishedAt}} {{.State.ExitCode}} {{index (index .HostConfig.DeviceRequests 0).DeviceIDs 0}}",
        name,
    ).split()
    start, finish = [docker_seconds(t) for t in fields[:2]]
    if int(fields[2]) != row["exit_code"]:
        raise RuntimeError("Docker exit code mismatch")
    row.update(
        started_at=fields[0],
        finished_at=fields[1],
        elapsed_s=round(finish - start, 3),
        gpu=int(fields[3]),
    )
    (out / "result.json").write_text(json.dumps(row, indent=2))
    return row


def collect(root, vision):
    """Rejoin detached containers after a supervisor interruption. Never start a new simulation."""

    def one(seed):
        name = f"anchor-p3-{os.getuid()}-{root.name}-{seed}"
        out = root / f"seed_{seed}"
        launch = out / "launch.json"
        row = (
            json.loads(launch.read_text())
            if launch.exists()
            else dict(seed=seed, status="failed", exit_code=None)
        )
        return finish_worker(out, row, name)

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, range(6)))
    devices = [r["gpu"] for r in rows[1:]]
    if len(set([vision, *devices])) != 6:
        raise RuntimeError("GPU mapping mismatch")
    batch = dict(
        seeds=rows, workers=devices, vision_gpu=vision, passed=all(r["status"] == "passed" for r in rows)
    )
    write_report(root, batch)
    return 0 if batch["passed"] else 1


def write_report(root, batch):
    if len(batch["seeds"]) == 6 and all(r.get("finished_at") for r in batch["seeds"]):

        def span(rows):
            def ts(t):
                return docker_seconds(t)

            return max(ts(r["finished_at"]) for r in rows) - min(ts(r["started_at"]) for r in rows)

        batch.update(
            elapsed_s=span(batch["seeds"]),
            parallel_s=span(batch["seeds"][1:]),
            timing="Docker StartedAt to FinishedAt",
        )

    (root / "batch.json").write_text(json.dumps(batch, indent=2, allow_nan=False))
    table = [
        "# Phase 3 多卡复测",
        "",
        f"视觉卡 {batch['vision_gpu']}，总耗时 {batch['elapsed_s']:.1f} 秒，五卡并行阶段 {batch['parallel_s']:.1f} 秒。",
        "",
        "|seed|GPU|退出码|路由|VLM 真/模拟|对极线重投影 px|独立误差 px|悬停 mm|入杯|残留|忽略|步数|成功|秒|视频|",
        "|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]

    def fmt(v, spec=".3f"):
        return "—" if v is None else format(v, spec)

    for r in batch["seeds"]:
        end = r.get("end") or {}
        seed = r["seed"]
        routes = " / ".join("".join(x) for x in r.get("routes", {}).values())
        vlm = r.get("vlm", {})
        errors = r.get("independent_opening_error_px", [])
        link = f"[RGB](seed_{seed}/episode.mp4)" if r.get("video") else "—"
        columns = [
            f"[{seed}](seed_{seed}/report.json)",
            r["gpu"],
            r["exit_code"] if r["exit_code"] is not None else "未核实",
            routes,
            f"{vlm.get('real', '—')}/{vlm.get('mock', '—')}",
            fmt(r.get("max_reprojection_px"), ".2e"),
            fmt(max(errors, default=None)),
            fmt(r.get("hover_xy_error_mm")),
            *(fmt(end.get(k + "_ratio"), ".2%") for k in ["inside", "residual", "ignored"]),
            end.get("step", "—"),
            r.get("task_success", "—"),
            r["elapsed_s"],
            link,
        ]
        table.append("|" + "|".join(map(str, columns)) + "|")
    for r in batch["seeds"]:
        if r.get("error"):
            table.append(f"\nSeed {r['seed']} · {r['error']}")
    table.extend(
        [
            "",
            "单个 seed 和并行阶段耗时使用 Docker 启动及退出时间，含渲染和仿真初始化。视频编码另行完成。",
            "",
        ]
    )
    for seed in (3, 5):
        report = root / f"seed_{seed}/report.json"
        if not report.exists():
            continue
        raw = json.loads(report.read_text())
        check = raw.get("openings", {}).get("receiver", {}).get("height_check")
        selected = raw.get("segment", {}).get("cup_cam_right_wrist", {})
        sub = f"seed_{seed}"
        table.extend(
            [
                f"### Seed {seed}",
                "",
                f"[候选与对极带]({sub}/cup_cam_right_wrist_candidates.png) · [选中掩码]({sub}/cup_cam_right_wrist_mask.png) · [上轮廓]({sub}/receiver_cam_head_support.png) · [匹配]({sub}/mug_center_matches.png)",
                "",
            ]
        )
        if check:
            table.append(
                f"腕视角选中第 {selected.get('rank')} 个候选。初始高度 {1000 * check['initial_z_m']:.1f} mm，轮廓高度 {1000 * check['contour_z_m']:.1f} mm，重对齐判定 {check['realigned']}。"
            )
        table.append("")
    if batch.get("error"):
        table.append("\n" + batch["error"])
    (root / "summary.md").write_text("\n".join(table) + "\n")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--allow-shared", action="store_true")
    parser.add_argument("--collect")
    parser.add_argument("--vision-index", type=int)
    args = parser.parse_args()
    if args.collect:
        if not re.fullmatch(r"parallel\.[a-zA-Z0-9_]+", args.collect) or args.vision_index is None:
            parser.error("Supply a parallel run ID and --vision-index")
        return collect(OUT / args.collect, args.vision_index)
    shared = args.allow_shared
    cards = inventory()
    for i, c in cards.items():
        print(f"GPU {i}   {c['used']}/{c['total']} MiB   {c['util']}%   processes {len(c['pids'])}")
    if not shared and sum(map(free, cards.values())) < 5:
        print("Paused: fewer than five free simulation GPUs")
        return 2
    old = resident()
    plan = shared_plan(cards) if shared else allocation(cards, old)
    if not plan:
        print("Paused: insufficient eligible GPUs")
        return 2
    print("Vision, simulations", plan, flush=True)
    if args.check:
        return 0
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise RuntimeError("License acceptance required")
    vision, gpus = plan
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="parallel.", dir=OUT))
    print(root, flush=True)
    (root / "memory_store").mkdir()
    start = time.monotonic()
    phase_b = None
    batch = dict(vision_gpu=vision, workers=gpus, seeds=[], passed=False, shared=shared)
    try:
        prepare(vision, old, shared)
        cold = worker(root, 0, gpus[0], vision, shared)
        batch["seeds"].append(cold)
        if cold["status"] != "passed" or not (root / "memory_store/index.json").is_file():
            raise RuntimeError("Cold start failed, warm workers not started")
        if shared:
            gpus = shared_plan(inventory(), [vision])
            if len(gpus) < 5:
                raise RuntimeError("Insufficient device memory at phase B")
            batch["workers"] = gpus
        demand_free(gpus, shared)
        print("Warm simulators", gpus, flush=True)
        phase_b = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            futures = []
            for seed, gpu in enumerate(gpus, 1):
                if seed > 1:
                    time.sleep(4)
                futures.append(pool.submit(worker, root, seed, gpu, vision, shared))
            for f in futures:
                batch["seeds"].append(f.result())
        batch["passed"] = all(r["status"] == "passed" for r in batch["seeds"])
    except Exception as exc:
        batch["error"] = str(exc)
    finally:
        batch.update(
            elapsed_s=time.monotonic() - start, parallel_s=time.monotonic() - phase_b if phase_b else 0.0
        )
        write_report(root, batch)
    return 0 if batch["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
