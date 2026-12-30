"""End-to-end offline Harness runner: Measured Briefing + Dev/Held-Out Graph Rollouts."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

from ..core.graph import GraphContext, GraphExecutor
from ..core.robot_api import RobotAPI
from ..envs.headless import headless
from ..envs.oracle.privileged_provider import VisibleSurfaceOracleProvider
from ..tasks import hang_mugs, pour_liquid_into_cup
from .briefing import measure_briefing
from .evidence import StepRecorder, episode_evidence, slice_node_evidence
from .report import slim_trace, write_evaluation_report

TASK_MODULES = {
    "pour_liquid_into_cup": pour_liquid_into_cup,
    "pour_liquid_into_cup_random": pour_liquid_into_cup,
    "hang_mugs": hang_mugs,
    "hang_mugs_random": hang_mugs,
}


def _run_split(
    adapter: Any,
    provider: VisibleSurfaceOracleProvider,
    task_name: str,
    task_mod: Any,
    seeds: list[int],
    split: str,
    split_dir: Path,
) -> dict[str, Any]:
    split_norm = split.strip().lower()
    is_dev = split_norm == "dev"
    split_dir.mkdir(parents=True, exist_ok=True)
    trials: list[dict[str, Any]] = []

    for seed in seeds:
        t0 = time.time()
        trial_dir = split_dir / f"seed_{seed}"
        if is_dev:
            trial_dir.mkdir(parents=True, exist_ok=True)

        reset_ok, last_exc = False, None
        for _ in range(2):
            try:
                adapter.reset(task_name, seed=int(seed))
                reset_ok = True
                break
            except Exception as exc:
                last_exc = exc
        if not reset_ok:
            trials.append(
                {
                    "seed": int(seed),
                    "success": False,
                    "reward": 0.0,
                    "steps": 0,
                    "termination_reason": f"reset_error:{type(last_exc).__name__}",
                    "pinned_joints": [],
                    "joint_margin": {},
                    "initial": None,
                    "final": None,
                    "node_evidence": {},
                    "graph_trace": [],
                    "keyframes": [],
                    "ik_stats": {},
                    "elapsed_s": round(time.time() - t0, 2),
                }
            )
            print(f"[{task_name} {split_norm} seed={seed}] RESET FAILED: {last_exc}", flush=True)
            continue

        recorder = StepRecorder(
            adapter,
            task_name,
            out_dir=trial_dir if is_dev else None,
            save_keyframes=is_dev,
            write_steps_file=is_dev,
            summary_every=2,
        )
        robot = RobotAPI(adapter, provider)
        graph = task_mod.build_graph()
        step_lim = int(getattr(adapter.env, "step_lim", 800))
        ctx = GraphContext(robot=robot, step_budget=step_lim)
        executor = GraphExecutor(graph, hooks=recorder.hooks())

        err_msg = None
        g_res: dict[str, Any] = {"terminal": "__abort__", "termination_reason": "exception", "trace": []}
        recorder.install()
        try:
            g_res = executor.run(ctx)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if is_dev:
                (trial_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            recorder.snapshot_now(include_particles=task_name.startswith("pour_liquid"))
            if is_dev:
                recorder.capture_keyframe("end")
            recorder.close()

        reward = float(adapter.env.reward_manager.get_reward(final_check=True)[0])
        success = bool(reward > 1.0 - 1e-3 and adapter.env.success[0])

        # Enforce slim_trace: delete PNGs on succeeded Dev trials; never keep images/privileged on Held-Out.
        if is_dev:
            freed = slim_trace(trial_dir, keep_images=(not success), strip_privileged=False)
        else:
            freed = slim_trace(trial_dir, keep_images=False, strip_privileged=True)

        ev = episode_evidence(recorder.rows)
        node_ev = slice_node_evidence(recorder.rows, recorder.node_visits)
        kept_keyframes = (
            []
            if (success or not is_dev)
            else [str(Path(p).relative_to(split_dir)) if Path(p).is_relative_to(split_dir) else str(p) for p in recorder.keyframes]
        )
        term_reason = err_msg or str(g_res.get("termination_reason") or ("done" if success else "task_not_satisfied"))

        trial = {
            "seed": int(seed),
            "success": success,
            "reward": reward,
            "steps": int(adapter.action_count),
            "termination_reason": term_reason,
            "pinned_joints": ev["pinned_joints"],
            "joint_margin": ev["joint_margin"],
            "initial": ev["initial"],
            "final": ev["final"],
            "node_evidence": node_ev,
            "graph_trace": g_res.get("trace") or [],
            "keyframes": kept_keyframes,
            "ik_stats": dict(robot.ik_stats),
            "slim_freed_bytes": freed,
            "elapsed_s": round(time.time() - t0, 2),
        }
        trials.append(trial)
        print(
            f"[{task_name} {split_norm} seed={seed}] success={success} steps={trial['steps']}/{step_lim} "
            f"ik={robot.ik_stats} pinned={ev['pinned_joints']} term={term_reason} freed={freed}B",
            flush=True,
        )

    report = write_evaluation_report(
        split_dir / "evaluation_report.json",
        trials,
        split=split_norm,
        task_name=task_name,
        metadata={"target_categories": list(task_mod.TARGET_CATEGORIES)},
    )
    return report


def run_harness(
    task_name: str,
    out_dir: Path,
    *,
    dev_seeds: list[int],
    heldout_seeds: list[int],
    do_briefing: bool = True,
) -> dict[str, Any]:
    if task_name not in TASK_MODULES:
        raise ValueError(f"Unsupported task {task_name!r}; expected one of {sorted(TASK_MODULES)}")
    task_mod = TASK_MODULES[task_name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}

    with headless(task_name, seed_dir=0, device=0, local_ik=True) as adapter:
        provider = VisibleSurfaceOracleProvider(adapter)
        if do_briefing and dev_seeds:
            briefing = measure_briefing(
                adapter,
                provider,
                task_name,
                dev_seeds,
                task_mod.TARGET_CATEGORIES,
                out_dir=out_dir / "dev",
            )
            outputs["briefing_path"] = str(out_dir / "dev" / "briefing.md")
            print(f"[{task_name}] Wrote Dev briefing for seeds {dev_seeds}", flush=True)
        if dev_seeds:
            outputs["dev"] = _run_split(adapter, provider, task_name, task_mod, dev_seeds, "dev", out_dir / "dev")
        if heldout_seeds:
            outputs["held_out"] = _run_split(
                adapter, provider, task_name, task_mod, heldout_seeds, "held_out", out_dir / "held_out"
            )

    (out_dir / "run_summary.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Harness briefing + Dev/Held-Out dry run")
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--dev-seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--heldout-seeds", nargs="*", type=int, default=[])
    parser.add_argument("--no-briefing", action="store_true")
    args = parser.parse_args()
    run_harness(
        args.task,
        Path(args.out),
        dev_seeds=list(args.dev_seeds),
        heldout_seeds=list(args.heldout_seeds),
        do_briefing=not args.no_briefing,
    )


if __name__ == "__main__":
    main()
