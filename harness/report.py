"""Structured evaluation reports, paired success/failure diffs, slim_trace, and Held-Out redaction."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .evidence import STEPS_FILE, plain

_DEV_SPLITS = {"dev"}


def tally(items: Sequence[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        key = str(item)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))


def wilson_ci(successes: int, total: int, z: float = 1.96) -> list[float]:
    """95% Wilson score confidence interval for binomial pass rate."""
    if total <= 0:
        return [0.0, 0.0]
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p90": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "p50": round(float(np.percentile(arr, 50.0)), 2),
        "p90": round(float(np.percentile(arr, 90.0)), 2),
        "max": round(float(np.max(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
    }


def _flatten_numbers(value: Any, prefix: str = "", limit: int = 120) -> dict[str, float]:
    out: dict[str, float] = {}

    def _visit(item: Any, path: str) -> None:
        if len(out) >= limit or isinstance(item, bool):
            return
        if isinstance(item, (int, float)) and math.isfinite(float(item)):
            out[path] = float(item)
        elif isinstance(item, Mapping):
            for k, v in item.items():
                _visit(v, f"{path}.{k}" if path else str(k))
        elif isinstance(item, (list, tuple)):
            for idx, v in enumerate(item[:12]):
                _visit(v, f"{path}[{idx}]")

    _visit(value, prefix)
    return out


def _trial_node_signals(trial: Mapping[str, Any]) -> dict[str, float]:
    signals: dict[str, float] = {}
    node_ev = trial.get("node_evidence") or {}
    for nid, info in sorted(node_ev.items()):
        signals.update(_flatten_numbers(info.get("metrics"), f"{nid}.metrics"))
        bounds = info.get("boundary") or []
        if bounds:
            signals.update(_flatten_numbers(bounds[-1].get("exit_state"), f"{nid}.exit_state"))
    return signals


def slim_trace(trial_dir: str | Path | None, *, keep_images: bool = False, strip_privileged: bool = False) -> int:
    """Clean camera images on passing trials (and privileged files on held-out trials).

    Returns total bytes freed.
    """
    if not trial_dir:
        return 0
    root = Path(trial_dir)
    if not root.is_dir():
        return 0
    freed = 0
    if not keep_images:
        kf = root / "keyframes"
        if kf.is_dir():
            for item in kf.rglob("*"):
                if item.is_file():
                    freed += item.stat().st_size
            shutil.rmtree(kf, ignore_errors=True)
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.mp4"):
            for item in root.glob(ext):
                if item.is_file():
                    freed += item.stat().st_size
                    item.unlink(missing_ok=True)
    if strip_privileged:
        for name in (STEPS_FILE, "traceback.txt"):
            p = root / name
            if p.is_file():
                freed += p.stat().st_size
                p.unlink(missing_ok=True)
    return freed


def build_graph_analysis(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-node success, step distributions, failure clusters, and paired diffs."""
    per_node_raw: dict[str, dict[str, Any]] = {}
    failure_clusters: list[str] = []
    terminal_nodes: list[str] = []

    for trial in trials:
        node_ev = trial.get("node_evidence") or {}
        trace = trial.get("graph_trace") or []
        failed_here: list[str] = []
        for nid, info in node_ev.items():
            row = per_node_raw.setdefault(
                nid,
                {
                    "episodes_reached": 0,
                    "episodes_ok": 0,
                    "episodes_fail": 0,
                    "visits": 0,
                    "sim_steps_list": [],
                    "causes": [],
                    "sample_pre_state": None,
                    "sample_exit_state": None,
                },
            )
            row["episodes_reached"] += 1
            row["visits"] += int(info.get("visits", 1))
            row["sim_steps_list"].append(int(info.get("sim_steps", 0)))
            failed = info.get("status") == "fail"
            if failed:
                row["episodes_fail"] += 1
                failed_here.append(nid)
                if info.get("cause"):
                    row["causes"].append(str(info["cause"]))
            else:
                row["episodes_ok"] += 1
            bounds = info.get("boundary") or []
            if bounds and row["sample_exit_state"] is None:
                row["sample_pre_state"] = bounds[0].get("pre_state")
                row["sample_exit_state"] = bounds[-1].get("exit_state")

        if not trial.get("success"):
            failure_clusters.append("|".join(failed_here) or str(trial.get("termination_reason") or "unknown"))
            if trace:
                terminal_nodes.append(str(trace[-1].get("node_id") or "unknown"))
            elif node_ev:
                terminal_nodes.append(list(node_ev.keys())[-1])
            else:
                terminal_nodes.append("none")

    total = max(1, len(trials))
    per_node: dict[str, Any] = {}
    for nid, row in sorted(per_node_raw.items()):
        steps_list = row["sim_steps_list"]
        per_node[nid] = {
            "episodes_reached": row["episodes_reached"],
            "reach_rate": round(row["episodes_reached"] / total, 4),
            "episodes_ok": row["episodes_ok"],
            "episodes_fail": row["episodes_fail"],
            "node_success_rate": round(row["episodes_ok"] / max(1, row["episodes_reached"]), 4),
            "visits": row["visits"],
            "total_sim_steps": int(sum(steps_list)),
            "mean_steps_per_visit": round(sum(steps_list) / max(1, row["visits"]), 2),
            "step_percentiles": _percentiles(steps_list),
            "failure_causes": tally(row["causes"]),
            "sample_pre_state": row["sample_pre_state"],
            "sample_exit_state": row["sample_exit_state"],
        }

    successes = [t for t in trials if t.get("success")]
    failures = [t for t in trials if not t.get("success")]
    paired: dict[str, Any] | None = None
    if successes and failures:
        good, bad = successes[0], failures[0]
        g_sig, b_sig = _trial_node_signals(good), _trial_node_signals(bad)
        deltas = {
            k: round(b_sig[k] - g_sig[k], 6)
            for k in sorted(set(g_sig) & set(b_sig))
            if abs(b_sig[k] - g_sig[k]) > 1e-9
        }
        paired = {
            "success_seed": good.get("seed"),
            "failure_seed": bad.get("seed"),
            "numeric_signal_deltas_failure_minus_success": deltas,
            "success_nodes": plain(good.get("node_evidence") or {}, 4),
            "failure_nodes": plain(bad.get("node_evidence") or {}, 4),
        }

    return {
        "per_node": per_node,
        "failure_clusters": tally(failure_clusters),
        "by_terminal_node": tally(terminal_nodes),
        "paired_success_failure": paired,
    }


def build_evaluation_report(
    trials: Sequence[Mapping[str, Any]],
    *,
    split: str = "dev",
    task_name: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build evaluation_report.json with strict Dev vs Held-Out redaction."""
    split_norm = str(split).strip().lower()
    n = len(trials)
    n_ok = sum(1 for t in trials if bool(t.get("success")))
    steps = [int(t.get("steps", 0)) for t in trials]
    base = {
        "split": split_norm,
        "redacted": split_norm not in _DEV_SPLITS,
        "task": task_name,
        "num_trials": n,
        "successes": n_ok,
        "success_rate": round(n_ok / max(1, n), 4),
        "wilson_ci_95": wilson_ci(n_ok, n),
        "steps": _percentiles(steps),
        "seeds": [int(t.get("seed", i)) for i, t in enumerate(trials)],
    }

    # Held-out / random / test splits NEVER expose privileged diagnostics, node diffs, or images.
    if split_norm not in _DEV_SPLITS:
        return base

    all_pinned = [j for t in trials for j in (t.get("pinned_joints") or [])]
    fail_reasons = [str(t.get("termination_reason") or "failed") for t in trials if not t.get("success")]
    ik_tot = {"calls": 0, "failures": 0, "line_fallbacks": 0}
    for t in trials:
        stats = t.get("ik_stats") or {}
        for k in ik_tot:
            ik_tot[k] += int(stats.get(k, 0))

    compact_trials = [
        {
            "seed": t.get("seed"),
            "success": bool(t.get("success")),
            "reward": plain(t.get("reward"), 4),
            "steps": int(t.get("steps", 0)),
            "termination_reason": t.get("termination_reason"),
            "pinned_joints": list(t.get("pinned_joints") or []),
            "joint_margin": plain(t.get("joint_margin") or {}, 4),
            "initial": plain(t.get("initial"), 4),
            "final": plain(t.get("final"), 4),
            "ik_stats": plain(t.get("ik_stats") or {}, 4),
            "keyframes": [] if t.get("success") else list(t.get("keyframes") or []),
        }
        for t in trials
    ]

    report = {
        **base,
        "metadata": plain(metadata or {}, 4),
        "ik_summary": ik_tot,
        "failure_summary": {
            "failed_seeds": [int(t.get("seed", -1)) for t in trials if not t.get("success")],
            "pinned_joints": tally(all_pinned),
            "by_termination_reason": tally(fail_reasons),
            "step_percentiles": _percentiles(steps),
        },
        "graph_analysis": build_graph_analysis(trials),
        "trials": compact_trials,
    }
    return report


def write_evaluation_report(
    out_path: Path,
    trials: Sequence[Mapping[str, Any]],
    *,
    split: str = "dev",
    task_name: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    report = build_evaluation_report(trials, split=split, task_name=task_name, metadata=metadata)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
