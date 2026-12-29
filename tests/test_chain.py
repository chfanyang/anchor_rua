import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.primitives import local_motion
from ..core.rigid_chain import RigidChain
from ..core.types import PartFrame, PartScale, rotate
from ..envs.robodojo_adapter import (
    TIP_OFFSETS,
    fingertip_offsets_tcp,
    flange_to_tcp,
    tcp_to_flange,
)


def part(name, pos, rot):
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = Rotation.from_rotvec(rot).as_matrix()
    return PartFrame("vessel", name, T, PartScale(0.1, 0.03, 0.0, 0.1), np.zeros((2, 3)), (), ())


class TransformTests(unittest.TestCase):
    def test_tcp(self):
        T = part("test", [0.4, -0.2, 0.1], [0.2, 1.4, -2.0]).T
        tcp = flange_to_tcp(T)
        np.testing.assert_allclose(tcp_to_flange(tcp), T)
        for d, offset in zip(TIP_OFFSETS.values(), fingertip_offsets_tcp()):
            np.testing.assert_allclose(T @ np.r_[d, 1], tcp @ np.r_[offset, 1])

    def test_independent_slots_and_pour(self):
        c = RigidChain()
        g = part("neck", [0.04, 0.3, 0.84], [0.3, 0.02, -0.5])
        r = part("rim", [0.04, 0.3, 0.91], [0, 0, 0])
        tcp = part("tcp", [0.04, 0.3, 0.83], [0.0, 0.0, 1.1]).T
        for arm in ("left", "right"):
            c.prepare(arm, g, [r])
            c.lock(arm, g, tcp)
        c.release("right")
        self.assertFalse(c.held("right"))
        for theta in np.linspace(0, 2.0, 16):
            target = local_motion(r.T, r.T, rotate("v", theta))
            cmd = c.tcp_goal("left", r, target)
            np.testing.assert_allclose(c.world_effector("left", r, cmd), target, atol=1e-10)
            np.testing.assert_allclose(
                cmd[:3, 3], r.T[:3, 3] - 0.08 * np.array([np.sin(theta), 0, np.cos(theta)])
            )


class MotionTests(unittest.TestCase):
    def test_x5_ik_and_fk(self):
        from ..envs.x5_ik import fk, solve

        q = np.array([-0.9, 1.3, 0.55, 0.75, -0.9, 0.7])
        T = fk(q)
        solution = solve(np.eye(4), T, q + 0.05)
        np.testing.assert_allclose(fk(solution), T, atol=1e-6)

    def test_width_gate(self):
        from dataclasses import replace

        from ..core.primitives import PrimitiveExecutor

        g = part("neck", [0.04, 0.3, 0.84], [0.3, 0.02, -0.5])
        g = replace(g, scale=PartScale(0.1, 0.11, 0, 0.1))
        self.assertEqual(PrimitiveExecutor(None, [], {}).align("ee", g).error, "INFEASIBLE_WIDTH")

    def test_wrong_object_rejected(self):
        from dataclasses import replace

        chain = RigidChain()
        g = part("neck", [0.04, 0.3, 0.84], [0, 0, 0])
        with self.assertRaises(ValueError):
            chain.prepare("left", g, [replace(g, obj="other")])


class PrimitiveTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock

        from ..core.primitives import ManualPart, PrimitiveExecutor
        from .test_geometry import camera

        self.adapter = Mock()
        self.tcp = np.eye(4)
        self.adapter.get_ee_pose.side_effect = lambda arm: self.tcp.copy()
        self.adapter.move_ee_pose.side_effect = self.move
        self.adapter.set_gripper.side_effect = lambda arm, width: dict(
            status="commanded", width_m=width or 0.03
        )
        self.views = [camera(0), camera(0.4)]
        for cam in self.views:
            cam.rgb.fill(125)
        start = ((320, 240), (200, 240))
        end = ((335, 240), (215, 240))
        self.ex = PrimitiveExecutor(
            self.adapter,
            self.views,
            {
                ("cup", "neck"): ManualPart(start, end, ((320, 234), (320, 246)), start),
                ("cup", "rim"): ManualPart(end, start, ((335, 234), (335, 246)), end),
            },
        )
        self.neck = self.ex.frame("cup", "neck")
        self.rim = self.ex.frame("cup", "rim")

    def move(self, arm, tcp, compliant=False):
        self.tcp = tcp.copy()
        return dict(reached=True)

    def test_manual_pipeline_rotates_about_moved_rim(self):
        from ..core.types import translate

        ex = self.ex
        self.assertAlmostEqual(self.neck.scale.W, 12 * 2 / 620)
        self.assertAlmostEqual(self.neck.scale.L, 0.05)
        self.assertTrue(ex.grip("open", target_part=self.neck).ok)
        self.assertAlmostEqual(self.adapter.set_gripper.call_args.args[1], self.neck.scale.W + 0.015)
        self.assertTrue(ex.align("ee", self.neck).ok)
        self.assertAlmostEqual(self.tcp[2, 3], 2.04)
        self.assertTrue(ex.drive("ee", self.neck, translate("w", -0.04)).ok)
        self.assertTrue(ex.grip("close", target_part=self.neck).ok)
        self.assertTrue(ex.drive(self.rim, self.rim, translate("w", 0.1)).ok)
        origin = ex.current(self.rim, "right")[:3, 3]
        self.assertAlmostEqual(origin[2], 2.1)
        trace = []
        ex.observer = lambda a, s, g, t: trace.append((g, t))
        self.assertTrue(ex.drive(self.rim, self.rim, rotate("v", np.pi / 2)).ok)
        self.assertGreater(len(trace), 10)
        for goal, tcp in trace:
            np.testing.assert_allclose(goal[:3, 3], origin, atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(tcp[:3, 3] - origin), 0.05)
        self.assertTrue(ex.grip("open").ok)
        self.assertFalse(ex.chain.held("right"))

    def test_bad_grasp_and_absent_measurement(self):
        self.adapter.set_gripper.side_effect = None
        self.adapter.set_gripper.return_value = dict(status="commanded", width_m=0.001)
        result = self.ex.grip("close", target_part=self.neck)
        self.assertEqual(result.error, "EMPTY_GRASP")
        self.assertFalse(self.ex.chain.held("right"))
        self.ex.servo = lambda *args: (self.views[0], np.zeros(2), None)
        self.assertEqual(self.ex.align("ee", self.neck).error, "MISSING_ANCHOR")

    def test_guard_stops_before_next_waypoint(self):
        from queue import SimpleQueue

        from ..core.primitives import ReprojectionGuard
        from ..core.types import translate

        queue = SimpleQueue()
        pixels = iter([(320, 240), (332, 240)])
        guard = ReprojectionGuard(
            lambda: (self.views[0], self.neck.T[:3, 3], next(pixels)), commands=queue
        )
        result = self.ex.drive("ee", self.neck, translate("w", 0.03), guard=guard)
        self.assertEqual(result.error, "DRIFT_DETECTED")
        self.assertEqual(self.adapter.move_ee_pose.call_count, 1)
        queue.put("stop")
        self.assertEqual(self.ex.align("ee", self.neck, guard=guard).error, "USER_OVERRIDE")
        self.assertEqual(guard.override, "stop")

    def test_visibility_and_parallax(self):
        from ..core.rgb_geometry import check_gripper_reprojection, triangulate_checked
        from .test_geometry import camera

        cam = self.views[0]
        near = camera(0.01)
        near.rgb.fill(125)
        with self.assertRaisesRegex(ValueError, "parallax"):
            triangulate_checked([(cam, (320, 240)), (near, (317, 240))])
        mask = np.zeros(cam.rgb.shape[:2], bool)
        mask[230:250, 310:330] = True
        T_behind = np.eye(4)
        T_behind[2, 3] = -1.0
        self.assertFalse(check_gripper_reprojection(T_behind, np.zeros((1, 3)), cam, mask).in_view)
