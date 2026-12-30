"""CPU unit tests for core/kinematics.py, core/robot_api.py, and core/part_geometry.py."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ..core import kinematics as kin
from ..core.part_geometry import (
    build_obstacle_cylinders,
    check_cylinder_collision,
    compute_detour_xy,
    fit_circular_rim,
    fit_constricted_neck,
    fit_protruding_loop,
    fit_protruding_pegs,
)
from ..core.perception_base import PerceptionProvider
from ..core.robot_api import MAX_GRIPPER_WIDTH_M, RobotAPI
from ..core.rgb_geometry import project_3d_to_2d
from ..core.types import CameraFrame, Object3D, ObstacleCylinder, Scene3D
from ..envs.oracle.privileged_provider import _pose_to_T, zbuffer_visible_mask


class _KinematicsMockAdapter:
    """Simulated dual-arm X5 adapter backed directly by core.kinematics FK."""

    def __init__(self) -> None:
        self.q = {
            "left": np.array([0.0, 0.3, 0.3, 0.0, 0.0, 0.0], dtype=np.float64),
            "right": np.array([0.0, 0.3, 0.3, 0.0, 0.0, 0.0], dtype=np.float64),
        }
        self._home = {a: v.copy() for a, v in self.q.items()}
        self.width = {"left": MAX_GRIPPER_WIDTH_M, "right": MAX_GRIPPER_WIDTH_M}
        self.action_count = 0
        self.ended = False
        self.commands: list[tuple[str, np.ndarray]] = []
        self.home_called = False

    def joints(self, arm: str) -> np.ndarray:
        return self.q[arm].copy()

    def fingers(self, arm: str) -> np.ndarray:
        return np.array([self.width[arm] * 0.5, self.width[arm] * 0.5], dtype=np.float64)

    def get_ee_pose(self, arm: str) -> np.ndarray:
        return kin.fk_tcp(arm, self.q[arm])

    def command_joints(self, arm: str, q, *, steps: int = 1, opening=None) -> None:
        q_arr = np.asarray(q, dtype=np.float64)
        for _ in range(steps):
            self.q[arm] = q_arr.copy()
            self.action_count += 1
            self.commands.append((arm, q_arr.copy()))
            if opening is not None:
                self.width[arm] = float(opening) * MAX_GRIPPER_WIDTH_M

    def set_gripper(self, arm: str, width_m: float) -> dict:
        self.width[arm] = 0.025 if width_m <= 0.002 else float(width_m)
        self.action_count += 1
        return {"status": "commanded", "width_m": self.width[arm]}

    def return_home(self, arm: str = "both") -> dict:
        self.home_called = True
        for a in (("left", "right") if arm == "both" else (arm,)):
            self.q[a] = self._home[a].copy()
        self.action_count += 1
        return {"reached": True, "steps": 1, "status": "home"}


class _MockProvider(PerceptionProvider):
    def __init__(self, scene: Scene3D) -> None:
        self._scene = scene

    def perceive_scene(self, target_categories=None) -> Scene3D:
        return self._scene


def _half_cylinder_cloud(cx, cy, z0, z1, r, *, n_theta=36, n_z=12, angle_span=(-np.pi / 2, np.pi / 2), noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    th = np.linspace(angle_span[0], angle_span[1], n_theta)
    zs = np.linspace(z0, z1, n_z)
    TT, ZZ = np.meshgrid(th, zs)
    pts = np.column_stack((cx + r * np.cos(TT.ravel()), cy + r * np.sin(TT.ravel()), ZZ.ravel()))
    return pts + rng.normal(0.0, noise, size=pts.shape) if noise > 0 else pts


class KinematicsUnitTests(unittest.TestCase):
    def test_10_seed_ik_precision_and_hard_joint_limits(self):
        rng = np.random.default_rng(123)
        for arm in ("left", "right"):
            for _ in range(8):
                # Sample feasible configurations inside measured limits that clear the table.
                q_true = np.array(
                    [
                        rng.uniform(-0.8, 0.8),
                        rng.uniform(0.45, 1.4),
                        rng.uniform(0.45, 1.5),
                        rng.uniform(-0.9, 0.9),
                        rng.uniform(-0.9, 0.9),
                        rng.uniform(-2.0, 2.0),
                    ]
                )
                if kin.clearance_violations(arm, q_true):
                    continue
                target = kin.fk_tcp(arm, q_true)
                res = kin.best_solution(arm, target, np.zeros(6))
                self.assertTrue(res.ok, f"{arm}: IK missed reachable pose: {res}")
                self.assertLess(res.pos_err_m, 0.002)
                self.assertLess(res.rot_err_deg, 1.0)
                self.assertFalse(res.collides)
                for val, (lo, hi) in zip(res.q, kin.JOINT_LIMITS):
                    self.assertGreaterEqual(val, lo - 1e-9)
                    self.assertLessEqual(val, hi + 1e-9)

        # Verify joint5 hard limit [-1.52, 1.52] is strictly respected even when seeded outside.
        target = kin.fk_tcp("right", [0.1, 0.8, 0.7, -0.3, 1.4, 0.2])
        res = kin.solve("right", target, [0.0, 0.5, 0.5, 0.0, 3.0, 0.0])
        self.assertLessEqual(res.q[4], kin.JOINT_LIMITS[4][1] + 1e-9)
        self.assertGreaterEqual(res.q[4], kin.JOINT_LIMITS[4][0] - 1e-9)

    def test_table_clearance_interception(self):
        # Pitch gripper down into the table below z=0.765 -> must flag fingertips/joints.
        bad_pose = np.eye(4)
        bad_pose[:3, :3] = kin.orientation(85.0, 0.0, 0.0)
        bad_pose[:3, 3] = [0.25, -0.15, 0.74]
        res = kin.solve("right", bad_pose, [0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
        self.assertTrue(res.collides)
        self.assertTrue(len(kin.clearance_violations("right", res.q)) > 0)

    def test_slerp_wrist_flip_protection_and_joint_fallback(self):
        # Start near a clean pose and ask line_path with a tight jump limit to trigger singularity rejection.
        q0 = np.array([0.0, 0.7, 0.7, 0.2, 0.0, 0.0])
        q1 = np.array([0.4, 1.0, 0.9, -0.4, 0.6, 2.2])
        t1 = kin.fk_tcp("right", q1)
        ways_ok, why_ok = kin.line_path("right", q0, t1, max_joint_jump_rad=0.6)
        # With default 0.6 rad threshold, check whether normal line path succeeds or triggers fallback cleanly.
        if why_ok is None:
            self.assertGreater(len(ways_ok), 1)
            # Now force an extreme 180 deg wrist twist in 1 large step to verify wrist-flip guard trips at > 0.6 rad.
            _, why_flip = kin.line_path("right", q0, t1, step_m=5.0, step_deg=360.0, max_joint_jump_rad=0.6)
            self.assertIsNotNone(why_flip)
            self.assertIn("0.6 rad", why_flip)

        # Verify RobotAPI.move_tcp falls back to joint space if line_path triggers wrist-flip guard.
        adapter = _KinematicsMockAdapter()
        adapter.q["right"] = q0.copy()
        api = RobotAPI(adapter)
        orig_line = kin.line_path
        try:
            kin.line_path = lambda *a, **kw: ([], "line passes singular pose (wrist flip > 0.6 rad)")
            res = api.move_tcp("right", t1, linear=True, check_table=True)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["path"], "joint_fallback")
            self.assertEqual(api.ik_stats["line_fallbacks"], 1)
        finally:
            kin.line_path = orig_line

    def test_empty_gripper_180_flip_selection(self):
        q0 = np.array([0.0, 0.85, 0.85, -0.2, 0.0, 0.05])
        base_pose = kin.fk_tcp("right", q0)
        # Rotate target 180 deg around TCP +X (roll flip): without flip_180 wrist must spin ~pi; with flip_180 it barely moves!
        flipped_target = base_pose.copy()
        flipped_target[:3, :3] = base_pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])

        no_flip = kin.best_solution("right", flipped_target, q0, allow_flip_180=False)
        with_flip = kin.best_solution("right", flipped_target, q0, allow_flip_180=True)
        self.assertTrue(no_flip.ok and with_flip.ok)
        self.assertTrue(with_flip.flipped_180)
        self.assertLess(
            float(np.sum(np.abs(np.asarray(with_flip.q) - q0))),
            float(np.sum(np.abs(np.asarray(no_flip.q) - q0))) - 1.5,
        )

        # RobotAPI must disable flip_180 while holding an object.
        adapter = _KinematicsMockAdapter()
        adapter.q["right"] = q0.copy()
        api = RobotAPI(adapter)
        api.holding["right"] = True
        res = api.move_tcp("right", flipped_target, allow_flip_180=True, linear=False)
        self.assertTrue(res["ok"])
        # Because holding=True, final TCP +Y should match flipped_target +Y (not unflipped base_pose).
        actual = api.get_tcp("right")
        self.assertGreater(float(actual[:3, 1] @ flipped_target[:3, 1]), 0.95)

    def test_joint_margins_and_pure_rgb_camera_calibration(self):
        mid_q = [0.5 * (lo + hi) for lo, hi in kin.JOINT_LIMITS]
        self.assertAlmostEqual(kin.min_joint_margin(mid_q), 0.5, places=4)
        pinned_q = list(mid_q)
        pinned_q[4] = kin.JOINT_LIMITS[4][1] - 0.01
        self.assertLess(kin.min_joint_margin(pinned_q), 0.02)

        K_h, T_h = kin.head_camera_calibration()
        cam = CameraFrame("cam_head", np.zeros((480, 640, 3), dtype=np.uint8), K_h, T_h)
        u, v, z = project_3d_to_2d(np.array([0.0, -0.05, 0.765]), cam)
        self.assertGreater(z, 0.3)
        self.assertAlmostEqual(u, 320.0, delta=2.0)
        self.assertTrue(100.0 < v < 400.0)

        K_w, T_w = kin.wrist_camera_calibration(kin.fk("right", [0.0, 0.6, 0.6, 0.0, 0.0, 0.0]))
        self.assertEqual(K_w.shape, (3, 3))
        self.assertEqual(T_w.shape, (4, 4))


class RobotAPIAndGeometryUnitTests(unittest.TestCase):
    def test_open_loop_guard_and_return_home_opens_gripper(self):
        pts = _half_cylinder_cloud(-0.15, -0.1, 0.765, 0.98, 0.015, seed=1)
        scene = Scene3D([Object3D("vessel", 0, pts, is_target=True)], table_z=0.765)
        adapter = _KinematicsMockAdapter()
        api = RobotAPI(adapter, _MockProvider(scene))

        self.assertEqual(len(api.perceive(["vessel"]).objects), 1)
        api.set_gripper("left", 0.0)
        self.assertTrue(api.holding["left"])
        with self.assertRaises(RuntimeError):
            api.perceive(["vessel"])
        res = api.return_home("both")
        self.assertTrue(res["reached"])
        self.assertTrue(adapter.home_called)
        self.assertFalse(api.holding["left"])
        self.assertAlmostEqual(adapter.width["left"], MAX_GRIPPER_WIDTH_M, places=4)

    def test_cylinder_collision_and_detour_helpers(self):
        short_obs = ObstacleCylinder(np.array([0.0, -0.20]), radius=0.04, z_top=0.86, name="short")
        hits = check_cylinder_collision([-0.20, -0.20, 0.85], [0.20, -0.20, 0.85], [short_obs])
        self.assertEqual([h.name for h in hits], ["short"])
        plan_short = compute_detour_xy([-0.20, -0.20, 0.85], [0.20, -0.20, 0.85], [short_obs], table_z=0.765)
        self.assertEqual(plan_short["detour_xy"], [])
        self.assertGreaterEqual(plan_short["z_cruise"], 0.86 + 0.044)

        tall_obs = ObstacleCylinder(np.array([0.0, -0.20]), radius=0.05, z_top=1.20, name="tall")
        plan_tall = compute_detour_xy([-0.20, -0.20, 0.85], [0.20, -0.20, 0.85], [tall_obs], table_z=0.765)
        self.assertEqual(len(plan_tall["detour_xy"]), 1)
        self.assertGreater(abs(plan_tall["detour_xy"][0][1] - (-0.20)), 0.07)

    def test_part_geometry_and_oracle_zbuffer(self):
        T = _pose_to_T([0.1, 0.2, 0.3], [0.70710678, 0.0, 0.0, 0.70710678])
        np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-5)

        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        T_cam = np.eye(4)
        T_cam[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
        T_cam[:3, 3] = [0.0, -0.6, 0.9]
        cam = CameraFrame("cam_head", np.zeros((480, 640, 3), dtype=np.uint8), K, T_cam)
        vis = zbuffer_visible_mask(
            np.array([[0.0, 0.0, 0.9], [0.002, 0.0, 0.9], [0.0, 0.08, 0.9]]), [cam], stride_px=3, depth_tol_m=0.008
        )
        self.assertTrue(vis[:2].all() and not vis[2])

        body = _half_cylinder_cloud(-0.12, -0.05, 0.765, 0.88, 0.041, noise=0.002, seed=10)
        neck = _half_cylinder_cloud(-0.12, -0.05, 0.88, 0.985, 0.014, noise=0.002, seed=11)
        obj = Object3D("vessel", 0, np.vstack((body, neck)), is_target=True)
        pf_neck = fit_constricted_neck(obj)
        self.assertTrue(pf_neck.valid)
        self.assertAlmostEqual(pf_neck.width, 0.028, delta=0.007)

        pf_rim = fit_circular_rim(obj, toward_pt=np.array([0.05, -0.05, 0.85]))
        self.assertTrue(pf_rim.valid and pf_rim.T[0, 0] > 0.95)

        rng = np.random.default_rng(21)
        loop_pts = np.column_stack((0.10 + rng.uniform(0.044, 0.062, 60), -0.10 + rng.normal(0.0, 0.003, 60), rng.uniform(0.79, 0.84, 60)))
        mug_body = _half_cylinder_cloud(0.10, -0.10, 0.765, 0.855, 0.038, angle_span=(-np.pi * 0.7, np.pi * 0.7), noise=0.002, seed=20)
        mug = Object3D("vessel", 1, np.vstack((mug_body, loop_pts)), parts={"handle": loop_pts}, is_target=True)
        loop = fit_protruding_loop(mug, "handle")
        self.assertTrue(loop.valid and loop.symmetry == "flip_180")
        grasp = fit_circular_rim(mug, avoid_pts=loop.pos, grasp_mode=True)
        self.assertTrue(grasp.valid and grasp.pos[0] - 0.10 < 0.01)

        pole = _half_cylinder_cloud(0.0, 0.02, 0.765, 1.08, 0.014, noise=0.0015, seed=30)
        s = np.linspace(0.02, 0.065, 45)
        b0 = np.column_stack((s, np.full_like(s, 0.02), 0.95 + 0.4 * s))
        stand = Object3D("stand", 2, np.vstack((pole, b0)), parts={"branch_0": b0}, is_target=True)
        self.assertEqual(len(fit_protruding_pegs(stand)), 1)

        bar = Object3D("bar", 3, np.column_stack((rng.uniform(-0.22, 0.22, 200), rng.uniform(-0.48, -0.42, 200), rng.uniform(0.78, 0.95, 200))), is_target=False)
        self.assertGreaterEqual(len(build_obstacle_cylinders(Scene3D([bar], table_z=0.765))), 2)


if __name__ == "__main__":
    unittest.main()
