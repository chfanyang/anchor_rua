"""Stereo RGB part binding and TCP-space execution. No simulator dependencies."""

from dataclasses import dataclass
from queue import Empty

import numpy as np
from scipy.spatial.transform import Rotation

from .rgb_geometry import (
    build_local_frame,
    compute_visual_servo_delta,
    estimate_part_scale,
    project_3d_to_2d,
    triangulate_checked,
)
from .rigid_chain import RigidChain
from .types import Arm, ExecResult, MotionSpec, PartFrame, checked_pose


@dataclass(frozen=True)
class PartObservations:
    # Each anchor contains corresponding (u,v) pixels in the two survey images.
    p1: tuple
    p2: tuple
    chord: tuple
    top: tuple
    fallback_axis: tuple = (1.0, 0.0, 0.0)
    width_view: int = 0
    p3: tuple | None = None


ManualPart = PartObservations  # Phase 2 API


class RuntimeInterrupt(RuntimeError):
    def __init__(self, event_type, *, user_text=None, error_px=None, observed=None):
        super().__init__(event_type)
        self.event_type = event_type
        self.user_text = user_text
        self.error_px = error_px
        self.observed = observed


class ReprojectionGuard:
    """Poll optional user commands and an RGB anchor measurement per waypoint."""

    def __init__(self, measure=None, drift_thresh_px=6.0, commands=None, *, interrupt=None):
        self.measure = measure
        self.drift_thresh_px = drift_thresh_px
        self.commands = commands
        self.override = None
        self.interrupt = interrupt
        self.error_px = None
        self.samples = 0

    def stop(self, event_type, **details):
        if self.interrupt is not False:
            raise RuntimeInterrupt(event_type, **details)
        return ExecResult(False, event_type)  # Phase 2 return-value API

    def poll(self):
        if self.commands is not None:
            try:
                self.override = self.commands.get_nowait()
            except Empty:
                pass
            else:
                return self.stop("USER_OVERRIDE", user_text=self.override)
        if self.measure is not None:
            observation = self.measure()
            if observation is None:  # known occlusion or insufficient local confidence
                return ExecResult(True)
            cam, anchor, seen = observation
            if seen is None:
                return ExecResult(False, "MISSING_ANCHOR")
            u, v, z = project_3d_to_2d(anchor, cam)
            error = np.linalg.norm(np.subtract(seen, [u, v]))
            self.samples += 1
            self.error_px = float(error)
            if z <= 0 or not np.isfinite(error) or error > self.drift_thresh_px:
                return self.stop("DRIFT_DETECTED", error_px=float(error), observed=seen)
        return ExecResult(True)


def local_motion(start, ref, motion: MotionSpec, fraction=1.0):
    """Translate on a local axis or orbit its line through the reference origin."""
    axis = ref[:3, "uvw".index(motion.axis)]
    amount = motion.amount * fraction
    result = start.copy()
    if motion.kind == "translate":
        result[:3, 3] += axis * amount
    else:
        R = Rotation.from_rotvec(axis * amount).as_matrix()
        result[:3, :3] = R @ start[:3, :3]
        result[:3, 3] = ref[:3, 3] + R @ (start[:3, 3] - ref[:3, 3])
    return result


class PrimitiveExecutor:
    def __init__(
        self,
        adapter,
        views,
        manual_parts,
        *,
        table_z=0.74,
        gripper_max_width_m=0.088,
        clear_margin_m=0.04,
        width_margin_m=0.015,
        observer=None,
        servo=None,
        rotation_step_rad=np.deg2rad(3.0),
    ):
        self.adapter = adapter
        self.views = views
        self.parts = manual_parts
        self.table_z = table_z
        self.max_width = gripper_max_width_m
        self.clear_margin = clear_margin_m
        self.width_margin = width_margin_m
        self.observer = observer
        self.servo = servo
        if not 0 < rotation_step_rad <= np.pi:
            raise ValueError("Invalid angular step")
        self.rotation_step = rotation_step_rad
        self.chain = RigidChain()
        self.frames = {}
        self.obstacles = {}
        self.avoid = ()

    def frame(
        self,
        obj,
        part,
        arm: Arm = "right",
        task_dir_hint=None,
        avoid_parts=None,
        alpha_u=0.0,
        local_offset_rpy=(0.0, 0.0, 0.0),
    ):
        """Bind a measured stereo pair after contact region selection."""
        if avoid_parts:
            raise NotImplementedError("Choose a clear contact region in the manual labels")
        spec = self.parts[obj, part]
        pixels = [spec.p1, spec.p2]
        if spec.p3 is not None:
            pixels.append(spec.p3)
        samples = [triangulate_checked(list(zip(self.views, pair, strict=True))) for pair in pixels]
        xyz = np.stack([sample[0] for sample in samples])
        T = build_local_frame(
            *xyz[:2],
            fallback_axis=spec.fallback_axis if task_dir_hint is None else task_dir_hint,
            p3=xyz[2] if spec.p3 is not None else None,
        )
        top = triangulate_checked(list(zip(self.views, spec.top, strict=True)))[0]
        scale = estimate_part_scale(
            *xyz[:2], self.views[spec.width_view], spec.chord, self.table_z, top
        )
        T[:3, 3] += T[:3, 0] * alpha_u * scale.L
        if part == "base":
            T[2, 3] = self.table_z
        T[:3, :3] = T[:3, :3] @ Rotation.from_euler("xyz", local_offset_rpy).as_matrix()
        frame = PartFrame(
            obj, part, T, scale, xyz, tuple(s[1] for s in samples), tuple(s[2] for s in samples)
        )
        self.frames[obj, part] = frame
        return frame

    def current(self, src, arm):
        tcp = self.adapter.get_ee_pose(arm)
        return tcp if src == "ee" else self.chain.world_effector(arm, src, tcp)

    def _move(self, src, goal, arm, compliant=False, guard=None):
        if guard is not None:
            try:
                result = guard.poll()
            except RuntimeInterrupt as event:
                # Preserve the original Phase 2 executor API for legacy callers.
                if guard.interrupt is None:
                    return ExecResult(False, event.event_type)
                raise
            if not result.ok:
                return result
        tcp = goal if src == "ee" else self.chain.tcp_goal(arm, src, goal)
        if self.avoid and not self.clear_path(self.adapter.get_ee_pose(arm), tcp, self.avoid):
            return ExecResult(False, "OBSTACLE_BLOCKED")
        status = self.adapter.move_ee_pose(arm, tcp, compliant=compliant)
        if not status["reached"]:
            return ExecResult(False, f"TCP failed: {status}, goal={tcp.tolist()}")
        if self.observer:
            self.observer(arm, src, goal, tcp)
        return ExecResult(True)

    def clear_path(self, start, end, names, padding=0.055):
        # Conservative TCP corridor against RGB-measured vertical bounding cylinders.
        a = start[:3, 3]
        v = end[:3, 3] - a
        for name in names:
            if name not in self.obstacles:
                return False
            part = self.obstacles[name]
            c = part.T[:3, 3]
            t = np.clip((c - a)[:2] @ v[:2] / max(v[:2] @ v[:2], 1e-12), 0, 1)
            if (
                np.linalg.norm((a + t * v - c)[:2]) < padding + part.scale.W / 2
                and min(a[2], a[2] + v[2]) < c[2] + part.scale.h_top + padding
            ):
                return False
        return True

    def align(
        self,
        src,
        dst: PartFrame,
        rel_pose=None,
        arm: Arm = "right",
        avoid_objs=None,
        visual_servo=True,
        guard: ReprojectionGuard | None = None,
    ):
        if src == "ee" and dst.scale.W > self.max_width:
            return ExecResult(False, "INFEASIBLE_WIDTH")
        if avoid_objs is not None:
            if any(k not in self.obstacles for k in avoid_objs):
                return ExecResult(False, "NO_OBSTACLE_MASKS")
            self.avoid = tuple(avoid_objs)
        if rel_pose is None:
            rel_pose = np.eye(4)
            rel_pose[2, 3] = dst.scale.h_top + self.clear_margin
        goal = dst.T @ checked_pose(rel_pose)
        if src == "ee":
            result = self._move(src, goal, arm, guard=guard)
            if not result.ok:
                return result
        else:
            start = self.current(src, arm)
            N = max(1, int(np.ceil(np.linalg.norm(goal[:3, 3] - start[:3, 3]) / 0.009)))
            diff = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
            N = max(N, int(np.ceil(np.linalg.norm(diff) / self.rotation_step)))
            for a in np.linspace(0.0, 1.0, N + 1)[1:]:
                waypoint = start.copy()
                waypoint[:3, 3] += a * (goal[:3, 3] - start[:3, 3])
                waypoint[:3, :3] = Rotation.from_rotvec(a * diff).as_matrix() @ start[:3, :3]
                result = self._move(src, waypoint, arm, guard=guard)
                if not result.ok:
                    return result
        if visual_servo and self.servo:
            # The measurement callback uses only RGB and returns an independently
            # measured pixel at the controlled origin (or its visible landmark).
            for _ in range(2):
                cam, expected, observed = self.servo(src, dst, goal, arm)
                if observed is None:
                    return ExecResult(False, "MISSING_ANCHOR")
                if np.linalg.norm(np.subtract(expected, observed)) < 1.0:
                    break
                current = self.current(src, arm)
                z = project_3d_to_2d(current[:3, 3], cam)[2]
                delta = compute_visual_servo_delta(expected, observed, z, cam)
                current[:3, 3] += delta
                result = self._move(src, current, arm, guard=guard)
                if not result.ok:
                    return result
        return ExecResult(True)

    def drive(
        self,
        src,
        ref_frame: PartFrame,
        motion: MotionSpec,
        arm: Arm = "right",
        compliant=False,
        guard: ReprojectionGuard | None = None,
    ):
        start = self.current(src, arm)
        ref = ref_frame.T
        if isinstance(src, PartFrame) and src.obj == ref_frame.obj:
            ref = self.chain.world_effector(arm, ref_frame, self.adapter.get_ee_pose(arm))
        step = 0.008 if motion.kind == "translate" else self.rotation_step
        N = max(1, int(np.ceil(abs(motion.amount) / step)))
        for i in range(1, N + 1):
            result = self._move(src, local_motion(start, ref, motion, i / N), arm, compliant, guard)
            if not result.ok:
                return result
        return ExecResult(True)

    def grip(self, action, arm: Arm = "right", target_part=None):
        if action == "close":
            if target_part is None:
                raise ValueError("Closing requires a grasp frame")
            parts = [p for p in self.frames.values() if p.obj == target_part.obj]
            self.chain.prepare(arm, target_part, parts)
            width = 0.0
        elif action == "open":
            width = (
                self.max_width
                if target_part is None
                else min(self.max_width, target_part.scale.W + self.width_margin)
            )
        else:
            width = float(action)
        status = self.adapter.set_gripper(arm, width)
        if status["status"] != "commanded":
            return ExecResult(False, status["status"])
        if action == "close":
            if status["width_m"] < 0.003:
                self.chain.release(arm)
                return ExecResult(False, "EMPTY_GRASP")
            self.chain.lock(arm, target_part, self.adapter.get_ee_pose(arm))
        elif width > 0:
            self.chain.release(arm)
        return ExecResult(True)
