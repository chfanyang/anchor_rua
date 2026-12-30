"""CPU unit tests for harness/{evidence,report,briefing,library,gate,slots}.py."""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core.graph import DONE, Graph, GraphContext, GraphExecutor, NodeResult, NodeSpec
from ..core.types import Object3D, Scene3D
from ..harness.briefing import measure_briefing
from ..harness.evidence import STEPS_FILE, StepRecorder, episode_evidence, read_rows, slice_node_evidence
from ..harness.gate import IncompleteComparison, compare_manipulation, compare_perception
from ..harness.library import DualTrackLibrary, LibraryError
from ..harness.report import build_evaluation_report, slim_trace, wilson_ci
from ..harness.slots import acquire_slot


class HarnessEvidenceAndReportTests(unittest.TestCase):
    def _simulate_trial(self, trial_dir: Path, *, seed: int, success: bool, split: str = "dev") -> dict:
        robot = SimpleNamespace(step_count=0, ended=False)
        rec = StepRecorder(None, "pour_liquid_into_cup", out_dir=trial_dir, save_keyframes=False, write_steps_file=True)

        def n_grasp(ctx: GraphContext) -> NodeResult:
            rec.record_step(0, {"right_joint4": 0.25}, {"bottle_tilt_deg": 0.0, "in_cup_ratio": 0.0})
            ctx.robot.step_count = 5
            # Passing trial stays clear; failing trial pins right_joint4 (< 0.02 after being >= 0.02).
            m = 0.20 if success else 0.008
            rec.record_step(5, {"right_joint4": m}, {"bottle_tilt_deg": 2.0, "in_cup_ratio": 0.0})
            return NodeResult("ok", metrics={"grip_width_m": 0.028 if success else 0.002})

        def n_pour(ctx: GraphContext) -> NodeResult:
            ctx.robot.step_count = 15
            ratio = 0.85 if success else 0.10
            rec.record_step(15, {"right_joint4": 0.18 if success else 0.01}, {"bottle_tilt_deg": 120.0, "in_cup_ratio": ratio})
            return NodeResult("ok" if success else "fail", cause=None if success else "low_pour", metrics={"in_cup": ratio})

        g = Graph(
            name="sim_pour",
            start="grasp",
            nodes={
                "grasp": NodeSpec("grasp", n_grasp, {"ok": "pour"}),
                "pour": NodeSpec("pour", n_pour, {"ok": DONE, "fail": DONE}),
            },
        )
        out = GraphExecutor(g, hooks=rec.hooks()).run(GraphContext(robot=robot))
        rec.close()

        # Create dummy keyframe PNGs to verify slim_trace cleanup behavior.
        kf_dir = trial_dir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        kf_path = kf_dir / "00_end.png"
        kf_path.write_bytes(b"fake_png_bytes_" * 20)

        is_dev = split == "dev"
        slim_trace(trial_dir, keep_images=(is_dev and not success), strip_privileged=(not is_dev))

        rows = read_rows(trial_dir / STEPS_FILE) if is_dev else rec.rows
        ev = episode_evidence(rows)
        node_ev = slice_node_evidence(rows, rec.node_visits)
        return {
            "seed": seed,
            "success": success,
            "reward": 1.0 if success else 0.0,
            "steps": robot.step_count,
            "termination_reason": "done" if success else "pour:low_pour",
            "pinned_joints": ev["pinned_joints"],
            "joint_margin": ev["joint_margin"],
            "initial": ev["initial"],
            "final": ev["final"],
            "node_evidence": node_ev,
            "graph_trace": out["trace"],
            "keyframes": [str(kf_path)] if kf_path.exists() else [],
            "ik_stats": {"calls": 10, "failures": 0, "line_fallbacks": 1},
        }

    def test_step_slicing_paired_diff_slim_trace_and_heldout_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_pass = self._simulate_trial(root / "dev_pass", seed=0, success=True, split="dev")
            t_fail = self._simulate_trial(root / "dev_fail", seed=1, success=False, split="dev")

            # Passing Dev trial images must be deleted by slim_trace; failing Dev trial keeps keyframes.
            self.assertFalse((root / "dev_pass" / "keyframes").exists())
            self.assertTrue((root / "dev_fail" / "keyframes" / "00_end.png").is_file())
            self.assertTrue((root / "dev_pass" / STEPS_FILE).is_file())

            # Pinned joint detected only on failing trial.
            self.assertEqual(t_pass["pinned_joints"], [])
            self.assertEqual(t_fail["pinned_joints"], ["right_joint4"])

            dev_report = build_evaluation_report([t_pass, t_fail], split="dev", task_name="pour_liquid_into_cup")
            self.assertFalse(dev_report["redacted"])
            self.assertEqual(dev_report["successes"], 1)
            self.assertEqual(dev_report["failure_summary"]["pinned_joints"], {"right_joint4": 1})
            ga = dev_report["graph_analysis"]
            self.assertIn("grasp", ga["per_node"])
            self.assertIn("pour", ga["per_node"])
            self.assertEqual(ga["per_node"]["pour"]["total_sim_steps"], 20)
            paired = ga["paired_success_failure"]
            self.assertIsNotNone(paired)
            self.assertEqual(paired["success_seed"], 0)
            self.assertEqual(paired["failure_seed"], 1)
            deltas = paired["numeric_signal_deltas_failure_minus_success"]
            self.assertAlmostEqual(deltas["pour.exit_state.in_cup_ratio"], -0.75, places=4)
            self.assertAlmostEqual(deltas["grasp.metrics.grip_width_m"], -0.026, places=4)

            # Held-Out split MUST strictly redact privileged fields and strip files.
            t_ho = self._simulate_trial(root / "ho_fail", seed=3, success=False, split="held_out")
            self.assertFalse((root / "ho_fail" / "keyframes").exists())
            self.assertFalse((root / "ho_fail" / STEPS_FILE).exists())
            ho_report = build_evaluation_report([t_ho], split="held_out", task_name="pour_liquid_into_cup")
            self.assertTrue(ho_report["redacted"])
            self.assertIn("wilson_ci_95", ho_report)
            self.assertEqual(ho_report["wilson_ci_95"], wilson_ci(0, 1))
            for forbidden_key in ("failure_summary", "graph_analysis", "paired_success_failure", "trials", "keyframes"):
                self.assertNotIn(forbidden_key, ho_report)
            # Random split must also redact.
            rand_report = build_evaluation_report([t_ho], split="random", task_name="pour_liquid_into_cup_random")
            self.assertTrue(rand_report["redacted"])
            self.assertNotIn("graph_analysis", rand_report)


class DualTrackLibraryAndGateTests(unittest.TestCase):
    def test_dual_track_freeze_readonly_tamper_and_anticheat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = DualTrackLibrary(root / "lib")

            # Freeze clean perception & manipulation revisions independently.
            p_src = root / "p_src"
            p_src.mkdir()
            (p_src / "estimator.py").write_text("def estimate(pts):\n    return len(pts)\n", encoding="utf-8")
            m_src = root / "m_src"
            m_src.mkdir()
            (m_src / "policy.py").write_text("def run_policy(ctx):\n    return 'ok'\n", encoding="utf-8")

            p_rev = lib.perception.freeze(p_src, parent=None, note="perc v0")
            m_rev = lib.manipulation.freeze(m_src, parent=None, note="manip v0")
            lib.perception.set_active(p_rev)
            lib.manipulation.set_active(m_rev)

            self.assertEqual(lib.perception.active(), p_rev)
            self.assertEqual(lib.manipulation.active(), m_rev)
            self.assertNotEqual(lib.perception.root, lib.manipulation.root)

            # Verify read-only 0o444 mode on frozen file.
            frozen_file = lib.manipulation.revision_path(m_rev) / "policy.py"
            self.assertEqual(stat.S_IMODE(frozen_file.stat().st_mode), 0o444)

            # Tampering must be caught by verify().
            frozen_file.chmod(0o644)
            frozen_file.write_text("def run_policy(ctx):\n    return 'hacked'\n", encoding="utf-8")
            with self.assertRaises(LibraryError):
                lib.manipulation.verify(m_rev)

            # Forbidden privileged import or private attribute must be rejected before freezing.
            bad_src = root / "bad_src"
            bad_src.mkdir()
            (bad_src / "cheat.py").write_text("from anchor_rua.envs.oracle import privileged_provider\n", encoding="utf-8")
            with self.assertRaises(LibraryError):
                lib.perception.freeze(bad_src, parent=p_rev)

            bad_priv = root / "bad_priv"
            bad_priv.mkdir()
            (bad_priv / "cheat2.py").write_text("def f(x):\n    return x._secret\n", encoding="utf-8")
            with self.assertRaises(LibraryError):
                lib.perception.freeze(bad_priv, parent=p_rev)

    def test_paired_zero_regression_gate_manipulation_and_perception(self):
        parent_m = [
            {"task": "pour", "seed": 0, "success": True, "score": 1.0},
            {"task": "pour", "seed": 1, "success": False, "score": 0.2},
            {"task": "pour", "seed": 2, "success": False, "score": 0.1},
        ]
        # Clean improvement with zero regression -> accepted.
        cand_good = [
            {"task": "pour", "seed": 0, "success": True, "score": 1.0},
            {"task": "pour", "seed": 1, "success": True, "score": 1.0},
            {"task": "pour", "seed": 2, "success": False, "score": 0.3},
        ]
        v_good = compare_manipulation(parent_m, cand_good)
        self.assertTrue(v_good["accepted"])
        self.assertEqual(v_good["improved_seeds"], [{"task": "pour", "seed": 1}])
        self.assertEqual(v_good["regressed_seeds"], [])

        # Net higher count (2 vs 1) BUT regresses seed 0 -> rejected by zero_seed_regression=True!
        cand_reg = [
            {"task": "pour", "seed": 0, "success": False, "score": 0.0},
            {"task": "pour", "seed": 1, "success": True, "score": 1.0},
            {"task": "pour", "seed": 2, "success": True, "score": 1.0},
        ]
        v_reg = compare_manipulation(parent_m, cand_reg, zero_seed_regression=True)
        self.assertFalse(v_reg["accepted"])
        self.assertEqual(v_reg["regressed_seeds"], [{"task": "pour", "seed": 0}])

        # Tie -> rejected.
        self.assertFalse(compare_manipulation(parent_m, parent_m)["accepted"])

        # Mismatched seeds -> IncompleteComparison.
        with self.assertRaises(IncompleteComparison):
            compare_manipulation(parent_m, cand_good[:2])

        # Perception track: lower Chamfer error -> accepted; higher error -> rejected.
        p_perc = [
            {"task": "pour", "seed": 0, "chamfer_mm": 6.2, "part_pos_err_mm": 8.0, "valid": True},
            {"task": "pour", "seed": 1, "chamfer_mm": 5.8, "part_pos_err_mm": 7.5, "valid": True},
        ]
        c_perc_better = [
            {"task": "pour", "seed": 0, "chamfer_mm": 4.1, "part_pos_err_mm": 5.0, "valid": True},
            {"task": "pour", "seed": 1, "chamfer_mm": 4.0, "part_pos_err_mm": 5.2, "valid": True},
        ]
        c_perc_worse = [
            {"task": "pour", "seed": 0, "chamfer_mm": 7.5, "part_pos_err_mm": 5.0, "valid": True},
            {"task": "pour", "seed": 1, "chamfer_mm": 5.8, "part_pos_err_mm": 5.2, "valid": True},
        ]
        self.assertTrue(compare_perception(p_perc, c_perc_better)["accepted"])
        self.assertFalse(compare_perception(p_perc, c_perc_worse)["accepted"])

    def test_slots_and_briefing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with acquire_slot(root / "slots", [0], per_gpu=1, min_free_gib=0.0) as g:
                self.assertEqual(g, 0)
                with self.assertRaises(TimeoutError):
                    with acquire_slot(root / "slots", [0], per_gpu=1, min_free_gib=0.0, poll_s=0.02, timeout_s=0.05):
                        pass
            # After exiting, slot must be released immediately.
            with acquire_slot(root / "slots", [0], per_gpu=1, min_free_gib=0.0) as g2:
                self.assertEqual(g2, 0)

            # Briefing generation smoke test.
            adapter = SimpleNamespace(
                env=SimpleNamespace(step_lim=400),
                reset=lambda task, seed=0: None,
                get_ee_pose=lambda arm: np.eye(4),
                joints=lambda arm: np.zeros(6),
                get_rgb_observations=lambda: {},
            )
            pts = np.array([[0.0, 0.0, 0.8], [0.02, 0.01, 0.9], [-0.02, -0.01, 0.85], [0.01, 0.02, 0.95], [0.0, -0.02, 0.88], [0.02, 0.0, 0.92]])
            provider = SimpleNamespace(perceive_scene=lambda target_categories=None: Scene3D([Object3D("bottle", 0, pts, is_target=True)], table_z=0.765))
            b = measure_briefing(adapter, provider, "pour_liquid_into_cup", [0, 1], ["bottle"], out_dir=root / "brief")
            self.assertEqual(b["dev_seeds"], [0, 1])
            self.assertTrue((root / "brief" / "briefing.json").is_file())
            self.assertTrue((root / "brief" / "briefing.md").is_file())
            self.assertIn("Measured Environment Briefing", (root / "brief" / "briefing.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
