"""Stage 1 regression tests: full-mask SoM, unified frame(), residuals, RGB scale, local_ik."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..agent.vlm_client import VLMClient
from ..core.config import default_archetypes, load_config
from ..core.part_binding import candidate_span_metrics, sample_mask_candidates
from ..core.part_memory import AnchorVisualSpec, Archetype, PartMemory, PartMemoryEntry
from ..core.primitives import ExecutionError, PrimitiveExecutor
from ..core.rgb_geometry import (
    build_local_frame,
    check_gripper_reprojection,
    estimate_part_scale_rgb,
    project_3d_to_2d,
    project_masks_to_table_cylinders,
)
from ..core.types import CameraFrame, PartFrame, PartScale
from ..envs.robodojo_adapter import RoboDojoAdapter, flange_to_tcp
from ..envs.x5_ik import fk
from ..tasks import pour_liquid_into_cup


def stereo_cameras():
    # Two cameras above a z=0.746 table looking down obliquely (similar to cam_head & wrist).
    K = np.array([[420.0, 0.0, 320.0], [0.0, 420.0, 240.0], [0.0, 0.0, 1.0]])

    def look_at(pos, target):
        pos = np.asarray(pos, float)
        z = np.asarray(target, float) - pos
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack((x, y, z))
        T[:3, 3] = pos
        return T

    rgb = np.full((480, 640, 3), 120, np.uint8)
    head = CameraFrame("cam_head", rgb.copy(), K, look_at([0.0, -0.42, 1.30], [0.0, 0.05, 0.85]))
    wrist = CameraFrame(
        "cam_right_wrist", rgb.copy(), K, look_at([0.22, -0.28, 1.08], [0.0, 0.05, 0.85])
    )
    return [head, wrist]


def project_cylinder_mask(cam, center_xy, z0, z1, radius):
    mask = np.zeros(cam.rgb.shape[:2], dtype=np.uint8)
    zs = np.linspace(z0, z1, 40)
    thetas = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = []
    for z in zs:
        for th in thetas:
            p = np.array([center_xy[0] + radius * np.cos(th), center_xy[1] + radius * np.sin(th), z])
            u, v, d = project_3d_to_2d(p, cam)
            if d > 0:
                pts.append([round(u), round(v)])
    hull = cv2.convexHull(np.asarray(pts, dtype=np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


class FullMaskSoMTests(unittest.TestCase):
    def test_som_candidates_cover_full_mask_without_clustering(self):
        shapes = {}
        # Tall narrow shape
        tall = np.zeros((200, 200), bool)
        tall[20:160, 88:112] = True
        tall[80:160, 74:126] = True
        shapes["tall"] = tall
        # Compact shape with side protrusion
        compact = np.zeros((200, 200), bool)
        compact[60:120, 60:115] = True
        compact[75:105, 115:132] = True
        shapes["compact"] = compact
        # L-shape
        lshape = np.zeros((200, 200), bool)
        lshape[30:150, 50:75] = True
        lshape[125:150, 50:155] = True
        shapes["lshape"] = lshape

        for name, mask in shapes.items():
            pts = sample_mask_candidates(mask, num_points=12)
            self.assertEqual(pts.shape, (12, 2))
            for x, y in pts.astype(int):
                self.assertTrue(mask[y, x], f"{name}: dot outside mask")
            metrics = candidate_span_metrics(mask, pts)
            self.assertGreaterEqual(metrics["span_ratio_x"], 0.70, f"{name}: {metrics}")
            self.assertGreaterEqual(metrics["span_ratio_y"], 0.70, f"{name}: {metrics}")
            self.assertGreaterEqual(metrics["min_pairwise_px"], 3.0, f"{name}: {metrics}")
            # Confirm top-to-bottom ordering (non-decreasing y), never grouped into separate clusters.
            self.assertTrue(np.all(np.diff(pts[:, 1]) >= 0))


class PureRGBGeometryAdditionsTests(unittest.TestCase):
    def test_estimate_part_scale_rgb_oblique_no_foreshortening(self):
        views = stereo_cameras()
        table_z = 0.746
        table_plane = (np.array([0.0, 0.0, 1.0]), -table_z)
        # Cylinder centered at (0, 0.05), base at table_z, height 0.24 m, radius 0.025 m (width 0.05 m).
        masks = [project_cylinder_mask(c, [0.0, 0.05], table_z, table_z + 0.24, 0.025) for c in views]
        p1 = np.array([0.0, 0.05, table_z + 0.18])
        p2 = np.array([0.0, 0.05, table_z + 0.24])
        T = build_local_frame(p1, p2, table_normal=(0, 0, 1), fallback_axis=(0, 1, 0))
        scale = estimate_part_scale_rgb(T, p1, p2, views, masks, table_plane)
        self.assertAlmostEqual(scale.L, 0.06, delta=1e-4)
        self.assertAlmostEqual(scale.W, 0.05, delta=0.006)
        self.assertAlmostEqual(scale.h_bottom, 0.18, delta=1e-4)
        self.assertAlmostEqual(scale.h_top, 0.06, delta=0.008)

    def test_project_masks_to_table_cylinders_and_gripper_reproj(self):
        views = stereo_cameras()
        table_z = 0.746
        table_plane = (np.array([0.0, 0.0, 1.0]), -table_z)
        mask = project_cylinder_mask(views[0], [0.08, 0.06], table_z, table_z + 0.12, 0.035)
        cyls = project_masks_to_table_cylinders({"target": mask}, views[0], table_plane)
        self.assertEqual(len(cyls), 1)
        c = cyls[0]
        self.assertEqual(c.name, "target")
        np.testing.assert_allclose(c.center_xy, [0.08, 0.06], atol=0.02)
        self.assertAlmostEqual(c.radius_m, 0.035, delta=0.01)
        self.assertAlmostEqual(c.z_max - c.z_min, 0.12, delta=0.025)

        T_ee = np.eye(4)
        T_ee[:3, 3] = [0.08, 0.06, table_z + 0.08]
        offsets = np.array([[0.0, 0.01, 0.0], [0.0, -0.01, 0.0]])
        rep_on = check_gripper_reprojection(T_ee, offsets, views[0], mask)
        self.assertTrue(rep_on.ok)
        self.assertEqual(rep_on.overlap_count, 2)

        T_far = np.eye(4)
        T_far[:3, 3] = [-0.25, 0.06, table_z + 0.08]
        rep_far = check_gripper_reprojection(T_far, offsets, views[0], mask, max_dist_px=10.0)
        self.assertFalse(rep_far.ok)
        self.assertGreater(rep_far.min_dist_px, 10.0)


class UnifiedFrameAndResidualsTests(unittest.TestCase):
    def _make_fake_vision(self, views, masks_by_obj, target_3d_by_anchor):
        """Synthetic vision service whose DINO features peak at true projected 3D landmarks."""
        vision = Mock()

        def segment(rgb, prompt, top_k=1):
            idx = 0 if np.array_equal(rgb, views[0].rgb) else 1
            m = masks_by_obj[prompt][idx]
            x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
            item = dict(mask=m, bbox=[x, y, x + w, y + h], score=0.95, grounding_score=0.8)
            return [item] if top_k > 1 else item

        # Encode normalized 3D landmark index into 8-dim feature vectors keyed by closest pixel.
        def feat_for_view_uv(rgb, uv):
            idx = 0 if np.array_equal(rgb, views[0].rgb) else 1
            cam = views[idx]
            best_k, best_d = 0, 1e9
            for k, pt in enumerate(target_3d_by_anchor):
                u, v, _ = project_3d_to_2d(pt, cam)
                d = np.hypot(uv[0] - u, uv[1] - v)
                if d < best_d:
                    best_k, best_d = k, d
            vec = np.zeros(8, dtype=np.float32)
            vec[best_k % 8] = 1.0
            vec[7] = max(0.0, 1.0 - best_d / 200.0)
            return vec / np.linalg.norm(vec)

        def dino_features(rgb, mask, coords):
            return np.stack([feat_for_view_uv(rgb, uv) for uv in coords])

        def dino_match(rgb, mask, bank):
            idx = 0 if np.array_equal(rgb, views[0].rgb) else 1
            cam = views[idx]
            k = int(np.argmax(np.asarray(bank)[0, :7]))
            pt = target_3d_by_anchor[k]
            u, v, _ = project_3d_to_2d(pt, cam)
            heat = np.full(mask.shape, 0.2, dtype=np.float32)
            ys, xs = np.where(mask)
            dists = np.hypot(xs - u, ys - v)
            vals = np.exp(-(dists**2) / (2 * 5.0**2))
            heat[ys, xs] = vals
            peak_idx = int(vals.argmax())
            hi = np.column_stack((xs[vals >= vals.max() - 0.055], ys[vals >= vals.max() - 0.055]))
            spread = float(np.sqrt(hi.var(0).sum())) if len(hi) > 1 else 0.0
            return dict(
                uv=[float(xs[peak_idx]), float(ys[peak_idx])],
                peak_score=float(vals[peak_idx]),
                spatial_spread_px=spread,
                high_score_coords=hi.tolist(),
                heatmap=heat,
            )

        def dino_match_epipolar(rgb, mask, q, line):
            idx = 0 if np.array_equal(rgb, views[0].rgb) else 1
            cam = views[idx]
            k = int(np.argmax(np.asarray(q)[0, :7]))
            pt = target_3d_by_anchor[k]
            u, v, _ = project_3d_to_2d(pt, cam)
            pts = np.asarray(line, float)
            scores = np.exp(-np.sum((pts - [u, v]) ** 2, axis=1) / (2 * 6.0**2))
            best = int(scores.argmax())
            return dict(
                uv=pts[best].tolist(),
                peak_score=float(scores[best]),
                spatial_spread_px=2.0,
                samples=pts.tolist(),
                scores=scores.tolist(),
                heatmap=np.zeros(mask.shape, np.float32),
            )

        vision.segment.side_effect = segment
        vision.dino_features.side_effect = dino_features
        vision.dino_match.side_effect = dino_match
        vision.dino_match_epipolar.side_effect = dino_match_epipolar
        return vision

    def test_unified_frame_routes_c_a_b_avoid_parts_and_memory_residuals(self):
        views = stereo_cameras()
        # Add texture to views so Route A isn't classified as uniform textureless.
        rng = np.random.default_rng(7)
        for v in views:
            v.rgb[:] = rng.integers(30, 230, v.rgb.shape, dtype=np.uint8)

        table_z = 0.746
        masks_obj = [project_cylinder_mask(c, [0.0, 0.05], table_z, table_z + 0.22, 0.025) for c in views]
        p_mid = np.array([0.0, 0.05, table_z + 0.14])
        p_top = np.array([0.0, 0.05, table_z + 0.21])
        vision = self._make_fake_vision(views, {"cylinder": masks_obj}, [p_mid, p_top])

        adapter = Mock()
        adapter.get_ee_pose.return_value = np.eye(4)
        adapter.move_ee_pose.return_value = dict(reached=True)
        adapter.set_gripper.return_value = dict(status="commanded", width_m=0.05)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config()
            # Configure non-zero memory residuals + custom TCP template to verify activation!
            custom_T = np.eye(4)
            custom_T[:3, :3] = Rotation.from_euler("z", 0.25).as_matrix()
            priors = [
                Archetype(
                    "elongated_shaft",
                    symmetry_type="point",
                    residual_alpha_u=0.2,
                    residual_vw_rpy=(0.1, 0.0, 0.0, 0.0, 0.1),
                    clear_margin_m=0.05,
                    width_margin_m=0.02,
                    T_part_from_tcp_template=custom_T.tolist(),
                ),
                Archetype("thin_rim", symmetry_type="contour", clear_margin_m=0.03),
            ]
            mem = PartMemory(tmp, priors)
            vlm = VLMClient("mock", mock=lambda img, prompt, groups: [groups[0][4], groups[1][0]])
            report = {}
            ex = PrimitiveExecutor(
                adapter, views, vision=vision, memory=mem, vlm=vlm, config=cfg, report=report
            )

            # 1) Cold start -> Route C
            f_cold = ex.frame("cylinder", "shaft", arm="left", archetype="elongated_shaft")
            self.assertEqual(
                [r["route"] for r in report["routing"]["cylinder::shaft"]["primary"]], ["C", "C"]
            )
            self.assertEqual(vlm.calls["mock"], 1)
            self.assertIn("som_span", report["routing"]["cylinder::shaft"])
            self.assertGreaterEqual(report["routing"]["cylinder::shaft"]["som_span"]["span_ratio_y"], 0.70)
            self.assertTrue(ex.commit_memory(task_success=True))

            # Verify Archetype.metric_offset actually shifted T from raw anchor p1!
            raw_shift = f_cold.T[:3, 3] - f_cold.anchors[0]
            self.assertGreater(np.linalg.norm(raw_shift), 0.005)

            # Verify grip("open") uses Archetype.width_margin_m (0.02) and align() uses T_part_from_tcp_template!
            self.assertTrue(ex.grip("open", arm="left", target_part=f_cold).ok)
            self.assertAlmostEqual(
                adapter.set_gripper.call_args.args[1], min(ex.max_width, f_cold.scale.W + 0.02), places=5
            )
            self.assertTrue(ex.align("ee", f_cold, arm="left").ok)
            goal_sent = adapter.move_ee_pose.call_args.args[1]
            expected_rel = custom_T.copy()
            expected_rel[2, 3] += f_cold.scale.h_top + 0.05
            np.testing.assert_allclose(goal_sent, f_cold.T @ expected_rel, atol=1e-6)

            # 2) Warm start -> Route A with 0 VLM calls
            vlm_disabled = VLMClient("disabled")
            ex2 = PrimitiveExecutor(
                adapter, views, vision=vision, memory=PartMemory(tmp, priors), vlm=vlm_disabled, config=cfg, report={}
            )
            f_warm = ex2.frame("cylinder", "shaft", arm="left", archetype="elongated_shaft")
            self.assertEqual(
                [r["route"] for r in ex2.report["routing"]["cylinder::shaft"]["primary"]], ["A", "A"]
            )
            self.assertEqual(sum(vlm_disabled.calls.values()), 0)
            self.assertLess(np.linalg.norm(f_warm.anchors[0] - p_mid), 0.01)

            # 3) Route B (uniform textureless object) + contour avoid_parts
            flat_views = stereo_cameras()  # uniform RGB -> texture=0 -> Route B
            flat_views[1].rgb[:] = 121
            mem_b = PartMemory(tmp, priors)
            mem_b.commit(
                [
                    PartMemoryEntry(
                        "cylinder::rim",
                        priors[1],
                        [
                            AnchorVisualSpec(np.eye(1, 8, dtype=np.float32), (-0.7, 0.8)),
                            AnchorVisualSpec(np.eye(1, 8, dtype=np.float32), (-0.7, -0.8)),
                        ],
                    )
                ],
                task_success=True,
            )
            flat_vision = self._make_fake_vision(flat_views, {"cylinder": masks_obj}, [p_mid, p_top])
            ex3 = PrimitiveExecutor(
                adapter, flat_views, vision=flat_vision, memory=mem_b, vlm=VLMClient("disabled"), config=cfg, report={}
            )
            # Place an avoid_part right on the right rim side so contour_choice must avoid it!
            blocker = PartFrame(
                "other",
                "blocker",
                build_local_frame([0.025, 0.05, table_z + 0.21], [0.025, 0.05, table_z + 0.22]),
                PartScale(0.02, 0.03, 0.2, 0.01),
                np.zeros((2, 3)),
                (),
                (),
            )
            f_rim = ex3.frame(
                "cylinder",
                "rim",
                arm="left",
                task_dir_hint=np.array([1.0, 0.0, 0.0]),
                avoid_parts=[blocker],
                archetype="thin_rim",
            )
            self.assertEqual(
                [r["route"] for r in ex3.report["routing"]["cylinder::rim"]["primary"]], ["B", "B"]
            )
            self.assertEqual(
                ex3.report["routing"]["cylinder::rim"]["stereo"][0]["mode"], "epipolar_canonical"
            )
            self.assertGreater(np.linalg.norm(f_rim.anchors[0] - blocker.T[:3, 3]), 0.01)


class LocalIKAndPourScriptTests(unittest.TestCase):
    def test_adapter_local_ik_move_and_gripper(self):
        q_state = {"left": np.array([-0.5, 1.0, 0.7, 0.3, -0.5, 0.1]), "right": np.zeros(6)}
        f_state = {"left": np.array([0.044, 0.044]), "right": np.array([0.044, 0.044])}
        base = np.eye(4)
        base[:3, 3] = [-0.2, -0.25, 0.75]

        def get_real_endpose(robot, env_ids):
            arm = robot.arm_name.replace("_arm", "")
            T = base @ fk(q_state[arm])
            quat_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
            return [np.r_[T[:3, 3], quat_xyzw[[3, 0, 1, 2]]]]

        def take_action(cmd):
            for arm in ("left", "right"):
                q_state[arm] = np.asarray(cmd[f"{arm}_arm_joint_state"], float).copy()
                val = float(cmd[f"{arm}_ee_joint_state"][0])
                finger = np.clip(val * 0.054 - 0.010, 0.0, 0.044)
                f_state[arm] = np.array([finger, finger])

        robots = [SimpleNamespace(arm_name="left_arm"), SimpleNamespace(arm_name="right_arm")]
        rm = SimpleNamespace(
            robot_list=robots,
            get_real_endpose=get_real_endpose,
            get_joint=lambda r, ids: [q_state[r.arm_name.replace("_arm", "")].copy()],
            get_end_effector_real_val=lambda r, ids: [f_state[r.arm_name.replace("_arm", "")].copy()],
        )
        env = SimpleNamespace(
            task_name="unit",
            num_envs=1,
            end_flag=[False],
            take_action_cnt=[0],
            obs_config={
                "vision": dict(
                    depth=False, approximate_depth=False, intrinsic_matrix=True, extrinsic_matrix=True
                )
            },
            robot_manager=rm,
            run_reward=Mock(),
            reset=Mock(),
            get_obs=lambda: {
                "state": {
                    f"{a}_{k}": (q_state[a].copy() if k == "arm_joint_state" else np.array([1.0]))
                    for a in ("left", "right")
                    for k in ("arm_joint_state", "ee_joint_state")
                }
            },
            take_action=take_action,
        )
        adapter = RoboDojoAdapter(env, local_ik=True)
        adapter.reset("unit", 0)
        q_goal = np.array([-0.6, 1.15, 0.65, 0.4, -0.55, 0.2])
        target_tcp = flange_to_tcp(base @ fk(q_goal))
        res = adapter.move_ee_pose("left", target_tcp, max_steps=60)
        self.assertTrue(res["reached"], res)
        np.testing.assert_allclose(adapter.get_ee_pose("left"), target_tcp, atol=1e-3)

        g_res = adapter.set_gripper("left", 0.050)
        self.assertEqual(g_res["status"], "commanded")
        self.assertAlmostEqual(g_res["width_m"], 0.050, delta=0.002)

    def test_pour_script_dual_arm_on_universal_executor(self):
        for arm in ("left", "right"):
            tcp = np.eye(4)
            adapter = Mock()
            adapter.ended = False
            adapter.get_ee_pose.side_effect = lambda a: tcp.copy()

            def move(a, goal, compliant=False):
                nonlocal tcp
                tcp = goal.copy()
                return dict(reached=True)

            adapter.move_ee_pose.side_effect = move
            adapter.set_gripper.side_effect = lambda a, w: dict(status="commanded", width_m=w or 0.03)
            adapter.joints.return_value = np.zeros(6)
            adapter.command_joints = Mock()

            side = 1.0 if arm == "left" else -1.0
            neck_T = build_local_frame([0.0, 0.0, 0.93], [0.0, 0.0, 0.98], fallback_axis=(0, 1, 0))
            rim_T = build_local_frame([0.015 * side, 0.0, 0.98], [-0.015 * side, 0.0, 0.98])
            cup_T = build_local_frame([0.12 * side, 0.0, 0.84], [0.15 * side, 0.0, 0.84])
            frames = {
                ("bottle", "neck"): PartFrame("bottle", "neck", neck_T, PartScale(0.05, 0.03, 0.184, 0.05), np.zeros((2, 3)), (), ()),
                ("bottle", "rim"): PartFrame("bottle", "rim", rim_T, PartScale(0.03, 0.03, 0.234, 0.0), np.zeros((2, 3)), (), ()),
                ("cup", "opening"): PartFrame("cup", "opening", cup_T, PartScale(0.03, 0.065, 0.094, 0.0), np.zeros((2, 3)), (), ()),
            }

            ex = PrimitiveExecutor(adapter, strict=True)
            ex.frame = lambda obj, part, arm=arm, **kw: ex.frames.setdefault((obj, part), frames[obj, part])
            pour_liquid_into_cup.run(ex, arm=arm, hold_steps=3)
            self.assertEqual(adapter.command_joints.call_count, 3)

            # Width > max_width must raise ExecutionError("INFEASIBLE_WIDTH") in strict mode!
            wide_neck = PartFrame("bottle", "neck", neck_T, PartScale(0.05, 0.095, 0.184, 0.05), np.zeros((2, 3)), (), ())
            frames["bottle", "neck"] = wide_neck
            ex_wide = PrimitiveExecutor(adapter, strict=True)
            ex_wide.frame = lambda obj, part, arm=arm, **kw: ex_wide.frames.setdefault((obj, part), frames[obj, part])
            with self.assertRaisesRegex(ExecutionError, "INFEASIBLE_WIDTH"):
                pour_liquid_into_cup.run(ex_wide, arm=arm, hold_steps=1)


if __name__ == "__main__":
    unittest.main()
