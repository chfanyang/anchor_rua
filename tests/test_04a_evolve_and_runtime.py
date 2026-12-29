"""Step 4A. Physical interventions and native evaluator taps stay inside this harness."""

import argparse
import json
import os
import traceback
import unittest
from pathlib import Path
from queue import SimpleQueue

import cv2
import numpy as np

from ..agent.vlm_client import VLMClient
from ..services.vision_client import VisionClient
from ..tasks.pour_motion import PourMotion, Settings, survey
from .test_03_part_memory import record_rgb, reset_layout, save_json
from .pour_eval import PourEvaluation

INSTRUCTION = "Approach the cup 25 mm higher for safety clearance and pour more gently using 0.9 degree tilt steps."


def move_receiver(env):
    # Isolated relative translation in the test fixture. No pose or displacement
    # enters the policy. Keep the table contact height and orientation unchanged.
    lm = env.scene_manager.layout_manager
    actor = lm.get_scene_object(0, lm.get_instance_name(0, "cup"))
    origin, orientation = actor.get_world_pose()
    shifted = origin.clone() if hasattr(origin, "clone") else origin.copy()
    shifted[0] += 0.09
    actor.set_world_pose(position=shifted, orientation=orientation)
    actual, _ = actor.get_world_pose()
    return float((actual[0] - origin[0]).item() * 1000)


def run_case(adapter, out, seed, case, store, client):
    from utils.cluttered_generator import UnStableError
    from ..agent.offline_evolve import run_script

    config = json.loads((out / "candidate.json").read_text())
    task = "pour_liquid_into_cup"
    report = dict(
        seed=seed,
        case=case,
        task=task,
        stage="survey",
        task_success=False,
        status="failed",
    )
    disabled = VLMClient("disabled", vision=client)
    patcher = VLMClient("local" if case == "override" else "disabled", vision=client)
    commands = SimpleQueue()

    def checkpoint(stage):
        if stage != "hover":
            return
        if case in ("control", "drift"):
            report["disturbance_step"] = adapter.action_count
            report["disturbance_mm"] = move_receiver(adapter.env)
            for _ in range(3):
                adapter.get_rgb_observations()
            # Refresh physics/render once at the held waypoint in both arms of the comparison.
            adapter.command_joints("left", adapter.joints("left"))
            cv2.imwrite(
                str(out / "moved.png"),
                adapter.get_rgb_observations()["cam_head"].rgb[:, :, ::-1],
            )
        elif case == "override":
            report["injected_step"] = adapter.action_count
            commands.put(INSTRUCTION)

    state = None
    try:
        reset_layout(adapter, task, seed, report, UnStableError)
        adapter.env.obs_manager.capture_render_passes = 3
        audit = PourEvaluation(adapter.env)
        try:
            with audit.listen(), record_rgb(adapter, out, report):
                settings = Settings(**config["settings"])
                ex = survey(adapter, client, disabled, store, out, report, settings)
                report["parameters_rgb"] = report.pop("parameters")
                report["script_lines"] = len(config["script"].splitlines())
                state = PourMotion(
                    ex,
                    settings,
                    client,
                    disabled,
                    patcher,
                    store,
                    out,
                    report,
                    guard=case != "control",
                    commands=commands,
                    checkpoint=checkpoint,
                    script=config["script"],
                )
                run_script(config["script"], state)
        finally:
            report["evaluation"] = audit.finish()
            end = report["evaluation"]["end"]
            report.update(actions=end["step"], task_success=end["task_success"])
        if report["task_success"]:
            report["status"] = "passed"
    except Exception:
        report["error"] = traceback.format_exc()
        print(report["error"], flush=True)
    finally:
        report["vlm"] = {
            k: disabled.calls[k] + patcher.calls[k] for k in disabled.calls
        }
        save_json(out / "report.json", report)
        if not report["task_success"]:
            if state and state.receiver:
                state.snapshot("failure")
            else:
                from ..agent.diagnostics import survey_failure

                survey_failure(out / "failure.png", adapter, report)
        print(
            "RESULT",
            case,
            seed,
            report["task_success"],
            report.get("actions"),
            flush=True,
        )


def main():
    from ..envs.headless import headless

    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument(
        "--case", choices=("gate", "control", "drift", "override"), required=True
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    store = Path("/memory_store")
    if (
        not (store / "index.json").is_file()
        or not os.statvfs(store).f_flag & os.ST_RDONLY
    ):
        raise RuntimeError("Read-only Phase 3 memory required")
    client = VisionClient(os.environ["ANCHOR_SOCKET"])
    with headless("pour_liquid_into_cup", seed_dir=0, local_ik=True) as adapter:
        run_case(adapter, args.out, args.seed, args.case, store, client)


if __name__ == "__main__":
    main()


class GuardTests(unittest.TestCase):
    def test_guard_boundary_and_preemption(self):
        from ..core.primitives import ReprojectionGuard, RuntimeInterrupt
        from .test_geometry import camera

        seen = iter([[340, 240], [341, 240]])
        q = SimpleQueue()
        guard = ReprojectionGuard(
            lambda: (camera(0), np.array([0, 0, 1.0]), next(seen)),
            20,
            q,
            interrupt=True,
        )
        self.assertTrue(guard.poll().ok)
        with self.assertRaises(RuntimeInterrupt) as ctx:
            guard.poll()
        self.assertEqual(ctx.exception.event_type, "DRIFT_DETECTED")
        self.assertAlmostEqual(ctx.exception.error_px, 21.0)
        q.put("stop")
        with self.assertRaises(RuntimeInterrupt) as ctx:
            guard.poll()
        self.assertEqual(ctx.exception.user_text, "stop")
        self.assertTrue(q.empty())

    def test_local_appearance(self):
        from .test_geometry import camera
        from ..tasks.pour_motion import Appearance
        from dataclasses import replace

        view = camera(0)
        rgb = np.zeros_like(view.rgb)
        rgb[230:251, 310:331] = np.random.default_rng(3).integers(0, 256, (21, 21, 3))
        a = Appearance(replace(view, rgb=rgb), rgb.any(axis=-1), np.array([0, 0, 1.0]))
        moved = replace(view, rgb=np.roll(rgb, 44, axis=1))
        np.testing.assert_allclose(a.locate(moved, np.array([320, 240])), [364, 240])
        self.assertIsNone(
            a.locate(replace(view, rgb=np.zeros_like(rgb)), np.array([320, 240]))
        )

    def test_drift_zero_model(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .test_chain import part
        from ..agent.runtime_patcher import RuntimePatcher
        from ..core.primitives import RuntimeInterrupt

        m = Mock()
        moved = part("rim", [0.09, 0, 1], [0] * 3)
        s = SimpleNamespace(
            receiver=part("rim", [0, 0, 1], [0] * 3), refresh=Mock(return_value=moved)
        )
        events = []
        RuntimePatcher(m, "p.frame()", events).handle(
            RuntimeInterrupt("DRIFT_DETECTED", observed=[300, 250]), "hover", s
        )
        self.assertIs(s.receiver, moved)
        s.refresh.assert_called_once_with([300, 250])
        self.assertEqual(events[0]["shift_mm"], 90)
        m.semantic.assert_not_called()


class SchemaTests(unittest.TestCase):
    def test_strict_json(self):
        from ..agent.vlm_client import strict_json

        for bad in ["[]", '{"x":NaN}', '{"x":0,"x":1}', "code {}", "{}{}"]:
            with self.assertRaises(ValueError):
                strict_json(bad)

    def test_pose_ban_and_limits(self):
        from ..agent.runtime_patcher import validate_patch
        from ..agent.offline_evolve import validate_proposal, PHYSICS

        for bad in (
            {"pose": [0] * 6},
            {"xyzrpy": [0] * 6},
            {"qpos": [0] * 7},
            {"T": np.eye(4).tolist()},
            {"local_offset_xyz": [0] * 6},
            {"local_offset_xyz": [0, 0, 1]},
            {"hold_steps": True},
            {"hold_steps": 20.5},
            {"pour_step_deg": float("nan")},
            {"approach_clearance_delta_m": 0.2},
            {"avoid_objs": ["../test"]},
            {"grasp_part": "0,0,1"},
        ):
            with self.assertRaises(ValueError):
                validate_patch(bad)
            with self.assertRaises(ValueError):
                validate_proposal(dict(category=PHYSICS, patch=bad))
        self.assertTrue(
            validate_patch({"avoid_objs": ["red_cup"], "local_offset_xyz": [0.1, 0, 0]})
        )

    def test_attribution_isolation(self):
        from ..agent.offline_evolve import validate_proposal, PERCEPTION, PHYSICS, LOGIC

        for c, good, bad in (
            (PERCEPTION, {"contour_extra_px": 2}, {"hold_steps": 20}),
            (PHYSICS, {"hold_steps": 18}, {"grasp_part": "handle"}),
            (LOGIC, {"restore_step": "lift"}, {"contour_extra_px": 3}),
        ):
            self.assertTrue(validate_proposal(dict(category=c, patch=good)))
            with self.assertRaises(ValueError):
                validate_proposal(dict(category=c, patch=bad))
        with self.assertRaises(ValueError):
            validate_proposal(dict(category="OTHER", patch={"hold_steps": 15}))

    def test_single_local_request_no_retry(self):
        from unittest.mock import Mock

        v = Mock()
        v.request.side_effect = TimeoutError()
        m = VLMClient("local", vision=v)
        with self.assertRaises(TimeoutError):
            m.semantic("one command")
        self.assertEqual(m.calls, {"real": 1, "mock": 0})
        v.request.assert_called_once()

    def test_script_safety_and_repair(self):
        from ..agent.offline_evolve import operations, candidate, baseline, LOGIC

        c = baseline()
        self.assertLessEqual(len(c["script"].splitlines()), 20)
        for invalid in (
            "    p.drive(1.0)",
            '    p.eval("code")',
            "    p.frame(pose)",
            "    import os",
        ):
            with self.assertRaises(ValueError):
                operations("def pour(p):\n" + invalid)
        broken = dict(c, script=c["script"].replace('    p.grip("open")\n', ""))
        fixed = candidate(
            broken,
            [dict(proposal=dict(category=LOGIC, patch=dict(restore_step="open")))],
        )
        self.assertEqual(fixed, c)
        with self.assertRaises(ValueError):
            operations(c["script"] + "    p.grip('close')\n")


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        from .test_chain import part
        from ..core.primitives import PrimitiveExecutor

        self.adapter = Mock()
        self.adapter.get_ee_pose.return_value = np.eye(4)
        self.adapter.move_ee_pose.return_value = dict(reached=True)
        self.ex = PrimitiveExecutor(self.adapter, [], {})
        self.a = part("body", [0.30, 0, 0], [0] * 3)
        self.b = part("handle", [0.1, 0, 0], [0] * 3)

    def test_switch_and_width(self):
        from dataclasses import replace
        from unittest.mock import Mock
        from ..agent.runtime_patcher import apply_patch

        self.ex.frame = Mock(return_value=self.b)
        target, cfg = apply_patch(
            self.ex, "left", self.a, Settings(), {"grasp_part": "handle"}
        )
        self.assertTrue(self.ex.align("ee", target, arm="left").ok)
        self.assertAlmostEqual(self.adapter.move_ee_pose.call_args.args[1][0, 3], 0.1)
        self.ex.frame.return_value = replace(
            self.a, scale=replace(self.a.scale, W=0.091)
        )
        with self.assertRaisesRegex(ValueError, "INFEASIBLE_WIDTH"):
            apply_patch(self.ex, "left", self.b, cfg, {"grasp_part": "body"})
        self.assertEqual(self.adapter.move_ee_pose.call_count, 1)

    def test_obstacle_patch_executes(self):
        from ..agent.runtime_patcher import apply_patch

        self.ex.obstacles["spare"] = self.b
        apply_patch(self.ex, "left", self.a, Settings(), {"avoid_objs": ["spare"]})
        self.assertEqual(
            self.ex.align("ee", self.a, arm="left").error, "OBSTACLE_BLOCKED"
        )
        self.adapter.move_ee_pose.assert_not_called()
        with self.assertRaises(ValueError):
            apply_patch(
                self.ex, "left", self.a, Settings(), {"avoid_objs": ["unknown"]}
            )
        self.assertEqual(self.ex.avoid, ("spare",))
        above = np.eye(4)
        above[2, 3] = 0.5
        self.adapter.get_ee_pose.return_value = above
        self.assertTrue(self.ex.align("ee", self.a, above, arm="left").ok)

    def test_override_prompt(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        from ..agent.runtime_patcher import RuntimePatcher
        from ..core.primitives import RuntimeInterrupt

        state = SimpleNamespace(
            ex=self.ex, settings=Settings(), arm="left", grasp=self.a
        )
        fake = Mock(last={})
        fake.semantic.return_value = dict(
            approach_clearance_delta_m=0.025, pour_step_deg=0.9
        )
        RuntimePatcher(fake, "p.align()", []).handle(
            RuntimeInterrupt("USER_OVERRIDE", user_text=INSTRUCTION), "hover", state
        )
        fake.semantic.assert_called_once()
        prompt = fake.semantic.call_args.args[0]
        self.assertNotIn("memory_store", prompt)
        from ..agent.runtime_patcher import SCHEMA

        self.assertIn("Task stage: hover", prompt)
        self.assertIn("p.align()", prompt)
        self.assertIn(json.dumps(SCHEMA), prompt)
        self.assertIn(INSTRUCTION, prompt)
        self.assertNotIn('"script":', prompt)
        self.assertGreater(
            prompt.index("Output ONLY a flat JSON"), prompt.index(INSTRUCTION)
        )
        self.assertAlmostEqual(state.settings.approach_clearance_delta_m, 0.025)
        self.assertAlmostEqual(state.settings.pour_step_deg, 0.9)

    def test_return_home_selection_and_smoothing(self):
        from ..envs.robodojo_adapter import RoboDojoAdapter
        from types import SimpleNamespace
        from unittest.mock import Mock

        for choice in ["left", "right", "both"]:
            q = {"left": np.zeros(6), "right": np.ones(6)}
            env = SimpleNamespace(
                num_envs=1,
                obs_config={
                    "vision": dict(
                        depth=False,
                        approximate_depth=False,
                        intrinsic_matrix=True,
                        extrinsic_matrix=True,
                    )
                },
                end_flag=[False],
                robot_manager=object(),
                task_name="unit",
                reset=Mock(),
            )
            adapter = RoboDojoAdapter(env)
            adapter.joints = lambda a: q[a].copy()
            adapter.reset("unit", 0)
            q["left"] += 0.38
            q["right"] -= 0.46
            adapter._commands = {a + "_arm_joint_state": v.copy() for a, v in q.items()}
            adapter._commands["left_ee_joint_state"] = [0.4]
            history = []

            def take(action):
                self.assertEqual(action["left_ee_joint_state"], [0.4])
                for a in q:
                    q[a] = action[a + "_arm_joint_state"].copy()
                history.append(np.stack(list(q.values())))

            env.take_action = take
            self.assertTrue(adapter.return_home(choice)["reached"])
            self.assertLessEqual(np.abs(np.diff(history, axis=0)).max(), 0.04)
            np.testing.assert_allclose(
                q["left"], 0.38 if choice == "right" else 0, atol=1e-8
            )
            np.testing.assert_allclose(q["right"], 0.54 if choice == "left" else 1)
            env.end_flag[0] = True
            self.assertFalse(adapter.return_home()["reached"])
            with self.assertRaises(ValueError):
                adapter.return_home("bad")

    def test_qualification(self):
        from ..agent.offline_evolve import gate, baseline, evolve

        def rows(n, steps):
            return [
                dict(
                    seed=k,
                    gpu=k,
                    task_success=k <= n,
                    steps=steps,
                    exit_code=0,
                    metrics=dict(task_success=k <= n),
                    vlm={"real": 0, "mock": 0},
                )
                for k in range(1, 6)
            ]

        old = rows(3, 370)
        for n, steps, ok in [
            (2, 340, False),
            (3, 369, False),
            (3, 354, True),
            (4, 380, True),
        ]:
            self.assertEqual(gate(old, rows(n, steps), baseline())["accepted"], ok)
        bad = rows(5, 320)
        bad[0]["vlm"]["real"] = 1
        with self.assertRaises(ValueError):
            gate(old, bad, baseline())
        with self.assertRaises(ValueError):
            evolve(6)


class RecoveryTests(unittest.TestCase):
    def test_independent_contour_retry_keeps_six_pixel_gate(self):
        from .test_03_robustness import camera
        from ..core.rgb_geometry import assess_opening, StereoFailure

        views = camera(0), camera(0.24)
        masks = []
        for x in (160, 70):
            m = np.zeros((240, 320), np.uint8)
            cv2.circle(m, (x, 92), 27, 1, -1)
            m[92:161, x - 27 : x + 28] = 1
            masks.append(m.astype(bool))
        initial = [[160, 110], [75, 136]]
        with self.assertRaises(StereoFailure):
            assess_opening(views, masks, initial)
        _, log = assess_opening(views, masks, initial, retry_contour=True)
        self.assertIn("reprojection error", log["rejected"])
        self.assertLess(log["contour_error_px"], 6)
        self.assertAlmostEqual(log["contour_z_m"], 0.20, delta=0.01)
        with self.assertRaises(StereoFailure):
            assess_opening(
                views,
                [masks[0], np.roll(masks[1], 32, axis=0)],
                initial,
                retry_contour=True,
            )

    def test_joint_step_cost(self):
        from ..agent.offline_evolve import return_cost, baseline, proposals, PHYSICS

        cfg = baseline()["settings"]
        cfg["return_step_deg"] = 4.0
        self.assertGreater(return_cost(cfg, 4), return_cost(cfg, 3.25))
        for p in proposals(cfg, stage="lower"):
            if p["category"] == PHYSICS:
                self.assertLess(
                    return_cost(cfg, p["patch"]["return_step_deg"]), return_cost(cfg, 4)
                )

    def test_mask_quantization_correction_is_bounded(self):
        from ..core.part_binding import supported_region
        from ..core.rgb_geometry import StereoFailure
        from ..agent.offline_evolve import validate_proposal, PERCEPTION

        mask = np.zeros((32, 32), bool)
        mask[5:19, 9:15] = True
        domain = np.zeros_like(mask)
        domain[8:12, 8:11] = True
        arc = [[8.35, 8], [8.35, 9]]
        for dist in (0, 0.5):
            with self.assertRaises(StereoFailure):
                supported_region(arc, mask, domain, dist)
        fixed, distance = supported_region(arc, mask, domain, 1.0)
        self.assertAlmostEqual(distance, 0.65)
        np.testing.assert_equal(fixed, [[9, 8], [9, 9]])
        subpixel = [[9.25, 8], [9.1, 9]]
        self.assertEqual(
            supported_region(subpixel, mask, domain, 1)[0].tolist(), subpixel
        )
        for bad in ([[6, 9]], [[10, 16]], [[-2, 4]]):
            with self.assertRaises(StereoFailure):
                supported_region(bad, mask, domain, 2)
        with self.assertRaises(ValueError):
            validate_proposal(dict(category=PERCEPTION, patch=dict(snap_support_px=3)))

    def test_qualification_requires_native_distinct_jobs(self):
        from ..agent.offline_evolve import gate, baseline

        def make_rows():
            return [
                dict(
                    seed=k,
                    gpu=k,
                    task_success=True,
                    steps=333,
                    exit_code=0,
                    metrics={"task_success": True},
                    vlm={"real": 0, "mock": 0},
                )
                for k in range(1, 6)
            ]

        for change in [
            dict(gpu=0),
            dict(gpu=2),
            dict(seed=2),
            dict(steps=401),
            dict(exit_code=143),
            dict(vlm={"real": 0, "mock": 1}),
            dict(metrics={"task_success": False}),
        ]:
            bad = make_rows()
            bad[0].update(change)
            with self.assertRaises(ValueError):
                gate(make_rows(), bad, baseline())
