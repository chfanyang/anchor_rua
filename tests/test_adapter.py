"""Contract tests for the X5 get_obs / take_action boundary without Isaac."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ..core.rgb_geometry import project_3d_to_2d
from ..envs.robodojo_adapter import CAMERAS, RoboDojoAdapter


class RGBView(dict):
    def __getitem__(self, key):
        if key not in {"color", "intrinsic_matrix", "extrinsic_matrix"}:
            raise AssertionError(f"Unexpected sensor read {key}")
        return super().__getitem__(key)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        vision = {}
        for i, name in enumerate(CAMERAS):
            T = np.eye(4)
            T[:3, 3] = [i * 0.1, 0, 1]
            vision[name] = RGBView(
                intrinsic_matrix=[[100, 0, 50], [0, 100, 40], [0, 0, 1]],
                extrinsic_matrix=T,
                color=np.zeros((80, 100, 3), np.uint8),
            )
        self.state = dict(
            left_ee_pose=[0.1, 0.1, 0, 1, 0, 0, 0],
            right_ee_pose=[0, 0, 0, 1, 0, 0, 0],
            left_ee_joint_state=[0.8],
            right_ee_joint_state=[1.0],
            left_arm_joint_state=[0] * 6,
            right_arm_joint_state=[1] * 6,
        )
        self.env = SimpleNamespace(
            task_name="pour_liquid_into_cup",
            num_envs=1,
            end_flag=[False],
            obs_config={
                "vision": dict(
                    depth=False, approximate_depth=False, intrinsic_matrix=True, extrinsic_matrix=True
                )
            },
            get_obs=Mock(return_value={"vision": vision, "state": self.state}),
            reset=Mock(),
            take_action=Mock(),
        )
        self.adapter = RoboDojoAdapter(self.env)

    def test_snapshot(self):
        self.adapter.reset(self.env.task_name, 7)
        self.env.reset.assert_called_once_with(seed=[7])
        cams, poses = self.adapter.snapshot()
        self.env.get_obs.assert_called_once()
        np.testing.assert_allclose(
            project_3d_to_2d(poses["left"][:3, 3], cams["cam_head"]), [74.5, 30, 1]
        )
        self.assertEqual(
            [c.name for c in self.adapter.capture_multi_view("right", [0, 0, 0])],
            ["cam_head", "cam_right_wrist"],
        )
        with self.assertRaises(ValueError):
            self.adapter.capture_multi_view("left", [0, 0, 2])

    def test_reject_bad_capture_settings(self):
        self.env.obs_config["vision"]["approximate_depth"] = True
        with self.assertRaises(ValueError):
            RoboDojoAdapter(self.env)

    def test_cartesian_action_holds_other_arm(self):
        target = np.array([[0, -1, 0, 0.2], [1, 0, 0, 0], [0, 0, 1, 0.5], [0, 0, 0, 1]])
        self.env.take_action.side_effect = lambda action: self.state.update(action)
        result = self.adapter.move_ee_pose("right", target, max_steps=2)
        self.assertTrue(result["reached"])
        action = self.env.take_action.call_args.args[0]
        np.testing.assert_allclose(action["right_ee_pose"], [0.2, -0.145, 0.5, 2**-0.5, 0, 0, 2**-0.5])
        np.testing.assert_array_equal(action["left_ee_pose"], [0.1, 0.1, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(action["left_ee_joint_state"], [0.8])
        self.assertEqual(len(action), 4)

    def test_motion_timeout_and_gripper(self):
        result = self.adapter.move_ee_pose("left", np.eye(4), max_steps=2)
        self.assertFalse(result["reached"])
        self.assertEqual(self.env.take_action.call_count, 2)
        self.adapter.set_gripper("left", 0.044)
        action = self.env.take_action.call_args.args[0]
        self.assertAlmostEqual(action["left_ee_joint_state"][0], 0.032 / 0.054)
        np.testing.assert_array_equal(action["right_arm_joint_state"], [1] * 6)
        with self.assertRaises(ValueError):
            self.adapter.set_gripper("right", 0.1)
