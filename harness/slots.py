"""Multi-GPU slot scheduler backed by flock and nvidia-smi VRAM checks.

Ported from PyRUA-Lean@origin/RSIJudge (src/pyrualean/learn/slots.py).
"""

from __future__ import annotations

import contextlib
import fcntl
import subprocess
import time
from collections.abc import Iterator, Sequence
from pathlib import Path


def free_gib() -> dict[int, float]:
    """Query free VRAM (GiB) per GPU via nvidia-smi; returns {} if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    free: dict[int, float] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            try:
                free[int(parts[0])] = float(parts[1]) / 1024.0
            except ValueError:
                continue
    return free


def _stagger(directory: Path, gap_s: float) -> None:
    if gap_s <= 0.0:
        return
    with (directory / "stagger.lock").open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        text = handle.read().strip()
        last = float(text) if text else 0.0
        wait = last + gap_s - time.time()
        if wait > 0.0:
            time.sleep(wait)
        handle.seek(0)
        handle.truncate()
        handle.write(str(time.time()))


@contextlib.contextmanager
def acquire_slot(
    root: str | Path,
    gpus: Sequence[int],
    *,
    per_gpu: int = 1,
    min_free_gib: float = 12.0,
    stagger_seconds: float = 0.0,
    poll_s: float = 2.0,
    timeout_s: float | None = None,
) -> Iterator[int]:
    """Hold one free GPU lockfile slot via flock and yield the GPU index."""
    if not gpus or per_gpu < 1:
        raise ValueError("gpus must be non-empty and per_gpu >= 1")
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    lock_specs = [
        (int(gpu), directory / f"gpu{int(gpu)}-{idx}.lock")
        for idx in range(int(per_gpu))
        for gpu in gpus
    ]
    deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None

    while True:
        free = free_gib() if min_free_gib > 0.0 else {}
        for gpu, path in lock_specs:
            if min_free_gib > 0.0 and free and free.get(gpu, 0.0) < float(min_free_gib):
                continue
            handle = path.open("a", encoding="utf-8")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                _stagger(directory, float(stagger_seconds))
                yield gpu
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"No GPU slot available within {timeout_s}s in {directory}")
        time.sleep(poll_s)
