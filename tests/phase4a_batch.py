"""Host-side container lifecycle. One UUID and one Kit cache per simulation."""

import concurrent.futures
import json
import os
import subprocess
import tempfile
import time

from ..run_phase3_parallel import (
    HERE,
    inventory,
    shared_plan,
    demand_free,
    check_vision,
    cli,
    encode,
)
from ..agent.offline_evolve import BASE, read, save


def worker(folder, case, seed, gpu, config):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "launch.json"
    if path.exists():
        row = read(path)
        if read(folder / "candidate.json") != json.loads(json.dumps(config)):
            raise ValueError("Refusing to reuse mismatched candidate")
    else:
        cards = demand_free([gpu], shared=True)
        check_vision(0, cards, shared=True)
        name = f"anchor-4a-{os.getuid()}-{case}-{seed}-{time.time_ns()}"
        tmp = tempfile.mkdtemp(prefix="anchor-4a-")
        save(folder / "candidate.json", config)
        cid = cli(
            "bash",
            str(HERE / "run_phase4a_worker.sh"),
            name,
            str(seed),
            str(gpu),
            cards[gpu]["uuid"],
            str(folder),
            str(BASE / "memory_store"),
            case,
            env={
                **os.environ,
                "TMPDIR": tmp,
                "CUDA_VISIBLE_DEVICES": cards[gpu]["uuid"],
            },
        )
        row = dict(case=case, seed=seed, container=cid, gpu=gpu, runtime=tmp, name=name)
        save(path, row)
        print("LAUNCH", name, gpu, flush=True)
    cid = row["container"]
    code = int(cli("docker", "wait", cid))
    with (folder / "isaac.log").open("w") as f:
        subprocess.run(
            ["docker", "logs", cid], stdout=f, stderr=subprocess.STDOUT, check=True
        )
    row.update(
        exit_code=code,
        times=cli(
            "docker", "inspect", "-f", "{{.State.StartedAt}} {{.State.FinishedAt}}", cid
        ),
    )
    if code or not (folder / "report.json").is_file():
        save(folder / "result.json", row)
        raise RuntimeError(f"Worker failed {folder}, code {code}")
    report = read(folder / "report.json")
    video = (
        "episode.mp4"
        if (folder / "episode.mp4").exists()
        else encode(folder, report["video"])
    )
    row.update(
        task_success=report["task_success"],
        steps=report["actions"],
        vlm=report["vlm"],
        video=video,
        metrics=report["evaluation"]["end"],
        hover_mm=report.get("hover_xy_error_mm"),
    )
    save(folder / "result.json", row)
    print("EXIT", case, seed, code, row["task_success"], row["steps"], flush=True)
    return row


def batch(root, jobs, config):
    root.mkdir(exist_ok=True, parents=True)
    pending = [j for j in jobs if not (root / j[0] / "launch.json").exists()]
    manifest = root / "source_manifest.json"
    if not manifest.exists() and pending:
        save(manifest, hashes())
    reserved = {
        read(root / j[0] / "launch.json")["gpu"] for j in jobs if j not in pending
    }
    if pending and read(manifest) != hashes():
        raise RuntimeError("Cannot mix source revisions in one batch")
    blocked = {int(x) for x in os.getenv("ANCHOR_AVOID_GPUS", "").split(",") if x}
    while True:
        cards = inventory()
        check_vision(0, cards, shared=True)
        available = shared_plan(cards, exclude=(0, *reserved, *blocked))
        if len(available) >= len(pending):
            break
        print("Waiting for GPU memory", available, flush=True)
        time.sleep(30)
    start = time.monotonic()
    if pending:
        save(root / "inventory.json", cards)
    plan = dict(zip(pending, available))
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        work = []
        for job in jobs:
            name, case, seed = job
            if work and job in pending:
                time.sleep(4)
            work.append(
                pool.submit(worker, root / name, case, seed, plan.get(job), config)
            )
        rows = [w.result() for w in work]
    from ..run_phase3_parallel import docker_seconds

    spans = [tuple(map(docker_seconds, row["times"].split())) for row in rows]
    duration = max(e for _, e in spans) - min(s for s, _ in spans)
    save(
        root / "batch.json",
        dict(rows=rows, elapsed_s=duration, collection_s=time.monotonic() - start),
    )
    return rows


def hashes():
    from hashlib import sha256

    paths = [
        p
        for name in ("core", "tasks", "agent", "services", "envs")
        for p in (HERE / name).glob("*.py")
    ]
    paths.extend((BASE / "memory_store").iterdir())
    return {
        str(p.relative_to(HERE)): sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
        if p.is_file()
    }


def audit_mounts(root):
    ids = [read(p)["container"] for p in root.glob("*/*/launch.json")]
    ids.append(f"anchor-vision-{os.getuid()}")
    rows = []
    for cid in ids:
        info = json.loads(cli("docker", "inspect", "-f", "{{json .Mounts}}", cid))
        mounts = {
            r["Destination"]: dict(path=r["Source"], readonly=not r["RW"]) for r in info
        }
        if any(
            not r["readonly"]
            for r in mounts.values()
            if r["path"].startswith("/mnt/hwdata/wangsen/")
        ):
            raise RuntimeError("Unexpected writable shared mount")
        if not mounts["/code/anchor_rua"]["readonly"]:
            raise RuntimeError("Code must be mounted read-only")
        if cid != ids[-1] and not mounts["/memory_store"]["readonly"]:
            raise RuntimeError("Bank must be mounted read-only")
        rows.append(dict(id=cid, mounts=mounts))
    save(root / "mounts.json", rows)


def deploy():
    from ..agent.offline_evolve import LIVE, gate, initial_rows

    frozen = read(LIVE / "frozen.json")
    path = LIVE / f"round_{frozen['round']}"
    winner = read(path / "batch.json")["rows"]
    if not frozen["gate"]["accepted"] or frozen["config"] != read(
        path / "candidate.json"
    ):
        raise ValueError("No qualified candidate")
    if not gate(initial_rows()[1:], winner, frozen["config"])["accepted"]:
        raise ValueError("Unqualified script")
    digest = hashes()
    if read(path / "source_manifest.json") != digest:
        raise RuntimeError("Qualified policy or memory changed before deployment")
    manifest = LIVE / "frozen_manifest.json"
    if manifest.exists() and read(manifest) != digest:
        raise RuntimeError("Frozen code or memory changed")
    save(manifest, digest)
    jobs = [
        ("seed_0", "gate", 0),
        ("control", "control", 0),
        ("drift", "drift", 0),
        ("override", "override", 0),
    ]
    batch(LIVE / "deployment", jobs, frozen["config"])
    audit_mounts(LIVE)
    if hashes() != digest:
        raise RuntimeError("Deployment touched frozen files")


def repeat_override():
    """Preserve the previous attempt. Allow only the user interrupt handler to differ."""
    from ..agent.offline_evolve import LIVE

    frozen = read(LIVE / "frozen.json")
    winner = LIVE / f"round_{frozen['round']}"
    original = read(LIVE / "frozen_manifest.json")
    if (
        not frozen["gate"]["accepted"]
        or frozen["config"] != read(winner / "candidate.json")
        or original != read(winner / "source_manifest.json")
        or original != read(LIVE / "deployment/source_manifest.json")
    ):
        raise ValueError("Missing baseline qualification")
    signature = hashes()
    changed = {
        k
        for k in original.keys() | signature.keys()
        if original.get(k) != signature.get(k)
    }
    if changed != {"agent/runtime_patcher.py"}:
        raise RuntimeError(f"Unexpected changes: {changed}")
    root = LIVE / "override_revision"
    if (root / "source_manifest.json").exists() and read(
        root / "source_manifest.json"
    ) != signature:
        raise RuntimeError("Override handler changed after launch")
    batch(root, [("override", "override", 0)], frozen["config"])
    audit_mounts(LIVE)
    if hashes() != signature:
        raise RuntimeError("Policy changed while executing override")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--override-only", action="store_true")
    if parser.parse_args().override_only:
        repeat_override()
    else:
        deploy()
