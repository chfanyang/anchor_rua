"""Unit tests for RigidChain, flange/TCP conversion, and local_motion."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.rigid_chain import RigidChain
from ..core.robot_api import local_motion
from ..core.types import PartFrame, PartScale, rotate
from ..envs.robodojo_adapter import (
    TIP_OFFSETS,
    fingertip_offsets_tcp,
    flange_to_tcp,
    tcp_to_flange,
)


def _part(name, pos, rot):
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = Rotation.from_rotvec(rot).as_matrix()
    return PartFrame("vessel", name, T, PartScale(0.1, 0.03, 0.0, 0.1), np.zeros((2, 3)), (), ())


class TransformAndChainTests(unittest.TestCase):
    def test_tcp_roundtrip_and_fingertips(self):
        T = _part("test", [0.4, -0.2, 0.1], [0.2, 1.4, -2.0]).T
        tcp = flange_to_tcp(T)
        np.testing.assert_allclose(tcp_to_flange(tcp), T)
        for d, offset in zip(TIP_OFFSETS.values(), fingertip_offsets_tcp()):
            np.testing.assert_allclose(T @ np.r_[d, 1], tcp @ np.r_[offset, 1])

    def test_independent_slots_and_orbit(self):
        c = RigidChain()
        g = _part("neck", [0.04, 0.3, 0.84], [0.3, 0.02, -0.5])
        r = _part("rim", [0.04, 0.3, 0.91], [0, 0, 0])
        tcp = _part("tcp", [0.04, 0.3, 0.83], [0.0, 0.0, 1.1]).T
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

    def test_wrong_object_rejected(self):
        chain = RigidChain()
        g = _part("neck", [0.04, 0.3, 0.84], [0, 0, 0])
        with self.assertRaises(ValueError):
            chain.prepare("left", g, [replace(g, obj="other")])


if __name__ == "__main__":
    unittest.main()
