"""Host orchestrator for Stage 1 honest pure-RGB baseline (Seed 0 cold-start -> Seeds 1-5 parallel)."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from ..run_phase3_parallel import (
    HERE,
    check_vision,
    cli,
    demand_free,
    docker_seconds,
    encode,
    inventory,
    shared_plan,
)

DEFAULT_OUT = HERE / "artifacts" / "refactor_stage1_live"


def launch_worker(out_root: Path, seed: int, gpu: int, vision_gpu: int) -> dict:
    seed_dir = out_root / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    bank_dir = out_root / "memory_store"
    bank_dir.mkdir(parents=True, exist_ok=True)
    cards = demand_free([gpu], shared=True)
    check_vision(vision_gpu, cards, shared=True)
    gpu_uuid = cards[gpu]["uuid"]
    name = f"anchor-s1-{os.getuid()}-{seed}-{time.time_ns()}"
    tmp = tempfile.mkdtemp(prefix=f"anchor-s1-s{seed}-")
    sock_dir = os.getenv("ANCHOR_SOCKET_DIR", f"/tmp/anchor-rua-vision-{os.getuid()}")

    # Source the untouched run_isaac.sh directly to preserve identical read-only container isolation.
    cmd = [
        "bash",
        "-euo",
        "pipefail",
        "-c",
        'here="$1"; gpu="$2"; gpu_uuid="$3"; run_dir="$4"; bank="$5"; '
        'worker_seed="$6"; name="$7"; socket_dir="$8"; '
        'module=anchor_rua.tests.test_03_part_memory; '
        'set -- --worker "$worker_seed" --record; '
        'source "$here/run_isaac.sh"',
        "stage1_worker",
        str(HERE),
        str(gpu),
        gpu_uuid,
        str(seed_dir),
        str(bank_dir),
        str(seed),
        name,
        sock_dir,
    ]
    cid = cli(
        *cmd,
        env={**os.environ, "TMPDIR": tmp, "CUDA_VISIBLE_DEVICES": gpu_uuid},
    )
    row = dict(seed=seed, gpu=gpu, gpu_uuid=gpu_uuid, container=cid, name=name, runtime=tmp)
    (seed_dir / "launch.json").write_text(json.dumps(row, indent=2))
    print(f"LAUNCH seed={seed} gpu={gpu} name={name}", flush=True)

    code = int(cli("docker", "wait", cid))
    row["exit_code"] = code
    (seed_dir / "container.exit").write_text(f"{code}\n")
    with (seed_dir / "isaac.log").open("w") as f:
        subprocess.run(["docker", "logs", cid], stdout=f, stderr=subprocess.STDOUT, check=True)
    times = cli("docker", "inspect", "-f", "{{.State.StartedAt}} {{.State.FinishedAt}}", cid)
    t0, t1 = [docker_seconds(s) for s in times.split()]
    row.update(times=times, elapsed_s=round(t1 - t0, 2))
    if (seed_dir / "worker.json").exists():
        row.update(json.loads((seed_dir / "worker.json").read_text()))
    if (seed_dir / "report.json").exists():
        rep = json.loads((seed_dir / "report.json").read_text())
        if "video" in rep and not (seed_dir / "episode.mp4").exists():
            row["video"] = encode(seed_dir, rep["video"])
        elif (seed_dir / "episode.mp4").exists():
            row["video"] = "episode.mp4"
    (seed_dir / "result.json").write_text(json.dumps(row, indent=2))
    print(
        f"DONE seed={seed} exit={code} ok={row.get('task_success')} "
        f"steps={(row.get('end') or {}).get('step')} routes={row.get('routes')} err={row.get('error')}",
        flush=True,
    )
    return row


def write_summary(out_root: Path, batch: dict):
    (out_root / "batch.json").write_text(json.dumps(batch, indent=2, allow_nan=False))
    lines = [
        "# Stage 1 Refactored Pure-RGB Baseline (`pour_liquid_into_cup`)",
        "",
        f"Git HEAD: `{batch.get('git_head')}` · Vision GPU: {batch.get('vision_gpu')} · "
        f"Native success: **{sum(1 for r in batch['seeds'] if r.get('task_success'))}/{len(batch['seeds'])}**",
        "",
        "| Seed | GPU | Routes | VLM (real/mock) | Max Reproj (px) | Hover XY (mm) | Inside | Residual | Ignored | Steps | Success | Error |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
    ]

    def fmt(v, spec=".2f"):
        return "—" if v is None else format(v, spec)

    for r in batch["seeds"]:
        end = r.get("end") or {}
        vlm = r.get("vlm") or {}
        routes = " / ".join("".join(v) for v in (r.get("routes") or {}).values())
        lines.append(
            f"| {r['seed']} | {r['gpu']} | {routes or '—'} | "
            f"{vlm.get('real', '—')}/{vlm.get('mock', '—')} | "
            f"{fmt(r.get('max_reprojection_px'), '.3e')} | {fmt(r.get('hover_xy_error_mm'))} | "
            f"{fmt(end.get('inside_ratio'), '.2%')} | {fmt(end.get('residual_ratio'), '.2%')} | "
            f"{fmt(end.get('ignored_ratio'), '.2%')} | {end.get('step', '—')} | "
            f"{r.get('task_success')} | {r.get('error') or '—'} |"
        )
    (out_root / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--vision-gpu", type=int, default=0)
    parser.add_argument("--seed0-only", action="store_true")
    parser.add_argument("--warm-only", action="store_true")
    args = parser.parse_args()

    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise RuntimeError("Set OMNI_KIT_ACCEPT_EULA=YES and ACCEPT_EULA=Y before launching Isaac Sim")

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    git_head = cli("git", "-C", str(HERE), "rev-parse", "--short", "HEAD")
    batch_path = out_root / "batch.json"
    if args.warm_only and batch_path.exists():
        batch = json.loads(batch_path.read_text())
        batch["seeds"] = [r for r in batch.get("seeds", []) if r.get("seed") == 0]
    else:
        cards = inventory()
        check_vision(args.vision_gpu, cards, shared=True)
        avail = shared_plan(cards, exclude=(args.vision_gpu,))
        if not avail:
            raise RuntimeError("No free simulation GPUs (>= 20 GiB free)")
        batch = dict(git_head=git_head, vision_gpu=args.vision_gpu, seeds=[])
        seed0_res = launch_worker(out_root, 0, avail[0], args.vision_gpu)
        batch["seeds"].append(seed0_res)
        write_summary(out_root, batch)
        if args.seed0_only:
            return
    if not (out_root / "memory_store" / "index.json").is_file():
        print("Seed 0 did not commit memory_store/index.json; warm Seeds 1-5 not started.", flush=True)
        return

    cards = inventory()
    check_vision(args.vision_gpu, cards, shared=True)
    warm_gpus = shared_plan(cards, exclude=(args.vision_gpu,))
    if len(warm_gpus) < 5:
        raise RuntimeError(f"Need 5 simulation GPUs for Seeds 1-5, found {warm_gpus}")
    print("Launching warm Seeds 1-5 on GPUs:", warm_gpus, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futs = []
        for seed, gpu in enumerate(warm_gpus[:5], 1):
            if seed > 1:
                time.sleep(4)
            futs.append(pool.submit(launch_worker, out_root, seed, gpu, args.vision_gpu))
        for fut in futs:
            batch["seeds"].append(fut.result())
    write_summary(out_root, batch)


if __name__ == "__main__":
    main()
