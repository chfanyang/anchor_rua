"""CPU unit tests for Phase A-1: Scene3D contracts, noisy partial-arc geometry, and 2.5D align."""

import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.part_geometry import (
    build_obstacle_cylinders,
    fit_circular_rim,
    fit_constricted_neck,
    fit_protruding_loop,
    fit_protruding_pegs,
)
from ..core.perception_base import PerceptionProvider
from ..core.primitives import PrimitiveExecutor, plan_25d_transition
from ..core.types import CameraFrame, Object3D, ObstacleCylinder, PartFrame, Scene3D, rotate
from ..envs.oracle.privileged_provider import _pose_to_T, zbuffer_visible_mask


def _half_cylinder_cloud(cx, cy, z0, z1, r, *, n_theta=36, n_z=12, angle_span=(-np.pi / 2, np.pi / 2), noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    th = np.linspace(angle_span[0], angle_span[1], n_theta)
    zs = np.linspace(z0, z1, n_z)
    TT, ZZ = np.meshgrid(th, zs)
    pts = np.column_stack((cx + r * np.cos(TT.ravel()), cy + r * np.sin(TT.ravel()), ZZ.ravel()))
    if noise > 0:
        pts = pts + rng.normal(0.0, noise, size=pts.shape)
    return pts


class _MockAdapter:
    def __init__(self):
        self.ee = {
            "left": self._pose([-0.25, -0.35, 1.00]),
            "right": self._pose([0.25, -0.35, 1.00]),
        }
        self.move_calls: list[dict] = []
        self.gripper_widths = {"left": 0.088, "right": 0.088}
        self.ended = False

    @staticmethod
    def _pose(xyz):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        T[:3, 3] = xyz
        return T

    def get_ee_pose(self, arm):
        return self.ee[arm].copy()

    def move_ee_pose(self, arm, T_world_from_ee, compliant=False, max_steps=60, *, tol_pos=None, tol_ang=None):
        self.move_calls.append({"arm": arm, "T": T_world_from_ee.copy(), "tol_pos": tol_pos, "tol_ang": tol_ang})
        self.ee[arm] = T_world_from_ee.copy()
        return {"status": "reached", "reached": True, "steps": 1}

    def set_gripper(self, arm, width_m):
        self.gripper_widths[arm] = width_m if width_m > 0 else 0.025
        return {"status": "commanded", "width_m": self.gripper_widths[arm]}

    def return_home(self, arm="both"):
        return {"reached": True, "steps": 1, "status": "home"}


class _MockProvider(PerceptionProvider):
    def __init__(self, scene: Scene3D):
        self._scene = scene

    def perceive_scene(self, target_categories=None) -> Scene3D:
        return self._scene


class PhaseA1UnitTests(unittest.TestCase):
    def test_scene3d_and_open_loop_guard(self):
        pts = _half_cylinder_cloud(-0.15, -0.1, 0.765, 0.98, 0.015, seed=1)
        obj = Object3D("vessel", 0, pts, is_target=True)
        scene = Scene3D([obj], table_z=0.765)
        adapter = _MockAdapter()
        ex = PrimitiveExecutor(adapter, _MockProvider(scene))

        snap = ex.perceive(["vessel"])
        self.assertEqual(len(snap.objects), 1)
        pf = fit_constricted_neck(obj)
        ex.grip("open", pf)
        ex.align("ee", pf)
        ex.grip("close", pf)
        # Re-perceiving while holding an object must be rejected.
        with self.assertRaises(RuntimeError):
            ex.perceive(["vessel"])

    def test_oracle_pose_conversion_and_zbuffer_culling(self):
        T = _pose_to_T([0.1, 0.2, 0.3], [0.70710678, 0.0, 0.0, 0.70710678])
        np.testing.assert_allclose(T[:3, 3], [0.1, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-5)

        # Camera at (0, -0.6, 0.9) looking along +Y.
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        T_cam = np.eye(4)
        T_cam[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)  # +Z_cam = +Y_world
        T_cam[:3, 3] = [0.0, -0.6, 0.9]
        cam = CameraFrame("cam_head", np.zeros((480, 640, 3), dtype=np.uint8), K, T_cam)

        front = np.array([[0.0, 0.0, 0.9], [0.002, 0.0, 0.9], [-0.002, 0.0, 0.9]])
        back_occluded = np.array([[0.0, 0.08, 0.9], [0.002, 0.08, 0.9]])
        vis = zbuffer_visible_mask(np.vstack((front, back_occluded)), [cam], stride_px=3, depth_tol_m=0.008)
        self.assertTrue(vis[:3].all())
        self.assertFalse(vis[3:].any())

    def test_noisy_half_arc_neck_and_rim_fitting(self):
        # Vessel with wide lower body (R=41 mm) and narrow upper neck (R=14 mm), only 180 deg visible + 2 mm noise.
        body = _half_cylinder_cloud(-0.12, -0.05, 0.765, 0.88, 0.041, noise=0.002, seed=10)
        neck = _half_cylinder_cloud(-0.12, -0.05, 0.88, 0.985, 0.014, noise=0.002, seed=11)
        obj = Object3D("vessel", 0, np.vstack((body, neck)), is_target=True)

        pf_neck = fit_constricted_neck(obj)
        self.assertTrue(pf_neck.valid)
        self.assertEqual(pf_neck.symmetry, "none")
        self.assertLess(np.linalg.norm(pf_neck.pos[:2] - [-0.12, -0.05]), 0.006)
        self.assertAlmostEqual(pf_neck.width, 0.028, delta=0.007)
        self.assertGreater(pf_neck.pos[2], 0.88)

        pf_rim = fit_circular_rim(obj, toward_pt=np.array([0.05, -0.05, 0.85]))
        self.assertTrue(pf_rim.valid)
        self.assertGreater(pf_rim.T[0, 0], 0.95)  # +u points toward +X
        self.assertGreater(pf_rim.pos[0], -0.12 + 0.008)  # edge offset toward target

    def test_noisy_half_arc_loop_and_rim_grasp_avoidance(self):
        # Cylindrical vessel centered at (0.1, -0.1) with visible handle protruding in +X.
        body = _half_cylinder_cloud(0.10, -0.10, 0.765, 0.855, 0.038, angle_span=(-np.pi * 0.7, np.pi * 0.7), noise=0.002, seed=20)
        rng = np.random.default_rng(21)
        loop_pts = np.column_stack((
            0.10 + rng.uniform(0.044, 0.062, 60),
            -0.10 + rng.normal(0.0, 0.003, 60),
            rng.uniform(0.79, 0.84, 60),
        ))
        obj = Object3D("vessel", 1, np.vstack((body, loop_pts)), parts={"handle": loop_pts}, is_target=True)

        loop = fit_protruding_loop(obj, "handle")
        self.assertTrue(loop.valid)
        self.assertEqual(loop.symmetry, "flip_180")
        self.assertGreater(loop.T[0, 0], 0.95)  # +u points radially along +X
        self.assertLess(abs(loop.T[0, 2]), 0.1)  # +w is orthogonal aperture normal (+Y or -Y)

        grasp = fit_circular_rim(obj, avoid_pts=loop.pos, grasp_mode=True)
        self.assertTrue(grasp.valid)
        # Grasp point should stay away from the +X handle side.
        self.assertLess(grasp.pos[0] - 0.10, 0.01)

    def test_protruding_pegs_and_obstacle_splitting(self):
        # Stand with central column + 2 visible oblique branches.
        pole = _half_cylinder_cloud(0.0, 0.02, 0.765, 1.08, 0.014, noise=0.0015, seed=30)
        rng = np.random.default_rng(31)
        s = np.linspace(0.02, 0.065, 45)
        b0 = np.column_stack((s, np.full_like(s, 0.02), 0.95 + 0.4 * s)) + rng.normal(0, 0.0015, (45, 3))
        b1 = np.column_stack((-s, np.full_like(s, 0.02), 1.02 + 0.4 * s)) + rng.normal(0, 0.0015, (45, 3))
        stand = Object3D("stand", 2, np.vstack((pole, b0, b1)), parts={"branch_0": b0, "branch_1": b1}, is_target=True)
        pegs = fit_protruding_pegs(stand)
        self.assertEqual(len(pegs), 2)
        self.assertLess(pegs[0].pos[2], pegs[1].pos[2])  # sorted lowest/most reachable first
        self.assertGreater(pegs[0].T[2, 2], 0.25)  # +w slopes upward

        # Elongated obstacle should split into 2-3 compact sub-cylinders.
        xs = rng.uniform(-0.22, 0.22, 200)
        ys = rng.uniform(-0.48, -0.42, 200)
        zs = rng.uniform(0.78, 0.95, 200)
        bar = Object3D("bar", 3, np.column_stack((xs, ys, zs)), is_target=False)
        cyls = build_obstacle_cylinders(Scene3D([bar], table_z=0.765))
        self.assertGreaterEqual(len(cyls), 2)

    def test_25d_avoidance_short_lift_vs_tall_detour_and_tolerances(self):
        short_obs = ObstacleCylinder(np.array([0.0, -0.20]), radius=0.04, z_top=0.86, name="short")
        z_c, det, ev = plan_25d_transition(
            np.array([-0.20, -0.20, 0.85]),
            np.array([0.20, -0.20, 0.85]),
            [short_obs],
            table_z=0.765,
        )
        self.assertEqual(det, [])
        self.assertGreaterEqual(z_c, 0.86 + 0.044)
        self.assertEqual(ev[0]["kind"], "lift_over")

        tall_obs = ObstacleCylinder(np.array([0.0, -0.20]), radius=0.05, z_top=1.20, name="tall")
        _, det2, ev2 = plan_25d_transition(
            np.array([-0.20, -0.20, 0.85]),
            np.array([0.20, -0.20, 0.85]),
            [tall_obs],
            table_z=0.765,
        )
        self.assertEqual(len(det2), 1)
        self.assertEqual(ev2[0]["kind"], "xy_detour")
        self.assertGreater(abs(det2[0][1] - (-0.20)), 0.07)

        # Verify align() relaxes tolerance on intermediate waypoints and uses strict tolerance on final goal.
        pts = _half_cylinder_cloud(0.15, -0.10, 0.765, 0.90, 0.02, seed=40)
        obj = Object3D("vessel", 0, pts, is_target=True)
        adapter = _MockAdapter()
        ex = PrimitiveExecutor(adapter, _MockProvider(Scene3D([obj], table_z=0.765)))
        ex.perceive(["vessel"])
        pf = fit_constricted_neck(obj)
        res = ex.align("ee", pf)
        self.assertTrue(res.ok)
        self.assertGreater(len(adapter.move_calls), 2)
        self.assertIsNotNone(adapter.move_calls[0]["tol_pos"])
        self.assertIsNone(adapter.move_calls[-1]["tol_pos"])

    def test_align_symmetry_branches(self):
        adapter = _MockAdapter()
        ex = PrimitiveExecutor(adapter)
        # Held part with flip_180 symmetry aligned to dst.
        grasp_T = np.eye(4)
        grasp_T[:3, 3] = [0.20, -0.20, 0.85]
        grasp = PartFrame.from_geometry(grasp_T, symmetry="flip_180", scale=(0.03, 0.03, 0.08), obj="obj_0", part="grasp")
        eff = PartFrame.from_geometry(grasp_T, symmetry="flip_180", scale=(0.03, 0.03, 0.03), obj="obj_0", part="loop")
        ex.grip("close", grasp)
        dst_T = np.eye(4)
        dst_T[:3, :3] = Rotation.from_euler("z", np.pi).as_matrix()
        dst_T[:3, 3] = [0.15, -0.15, 0.95]
        dst = PartFrame.from_geometry(dst_T, symmetry="none", scale=(0.04, 0.02, 0.02), obj="obj_1", part="peg")
        res = ex.align(eff, dst, approach_dist=0.02)
        self.assertTrue(res.ok)


if __name__ == "__main__":
    unittest.main()
