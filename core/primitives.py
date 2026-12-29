"""Stereo RGB part binding and TCP-space 4-primitive execution. No simulator imports."""

from dataclasses import dataclass
from pathlib import Path
from queue import Empty

import numpy as np
from scipy.spatial.transform import Rotation

from .config import load_config, resolve_archetype_name, table_plane_from_config
from .part_binding import bind_part
from .rgb_geometry import (
    build_local_frame,
    compute_visual_servo_delta,
    estimate_part_scale,
    estimate_part_scale_rgb,
    project_3d_to_2d,
    project_masks_to_table_cylinders,
    segment_scene,
    triangulate_checked,
)
from .rigid_chain import RigidChain
from .types import Arm, CylinderObstacle, ExecResult, MotionSpec, PartFrame, checked_pose


@dataclass(frozen=True)
class PartObservations:
    # Manual stereo observations (legacy Phase 2 dry-run API).
    p1: tuple
    p2: tuple
    chord: tuple
    top: tuple
    fallback_axis: tuple = (1.0, 0.0, 0.0)
    width_view: int = 0
    p3: tuple | None = None


ManualPart = PartObservations


class ExecutionError(RuntimeError):
    """Raised in strict mode when a primitive returns ExecResult(ok=False)."""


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
        return ExecResult(False, event_type)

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
            if observation is None:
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
    """Frozen 4-primitive API: frame, align, drive, grip."""

    def __init__(
        self,
        adapter,
        views=None,
        manual_parts=None,
        *,
        vision=None,
        memory=None,
        vlm=None,
        config=None,
        table_z=None,
        gripper_max_width_m=None,
        clear_margin_m=None,
        width_margin_m=None,
        observer=None,
        servo=None,
        rotation_step_rad=None,
        out_dir: Path | None = None,
        report: dict | None = None,
        strict: bool = False,
    ):
        self.config = config if config is not None else load_config()
        tp_n, tp_d = table_plane_from_config(self.config)
        self.table_normal = tp_n
        self.table_z = float(-tp_d) if table_z is None else float(table_z)
        self.table_plane = (self.table_normal, -self.table_z)

        grip_cfg = self.config["gripper"]
        self.adapter = adapter
        self.views = list(views) if views is not None else []
        self.parts = manual_parts if manual_parts is not None else {}
        self.vision = vision
        self.memory = memory
        self.vlm = vlm
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.report = report if report is not None else {}
        self.strict = strict

        self.max_width = (
            float(grip_cfg["max_width_m"])
            if gripper_max_width_m is None
            else float(gripper_max_width_m)
        )
        self.clear_margin = (
            float(grip_cfg["clear_margin_m"]) if clear_margin_m is None else float(clear_margin_m)
        )
        self.width_margin = (
            float(grip_cfg["width_margin_m"]) if width_margin_m is None else float(width_margin_m)
        )
        self.obstacle_padding = float(grip_cfg.get("obstacle_padding_m", 0.055))
        step_rad = (
            np.deg2rad(float(grip_cfg["rotation_step_deg"]))
            if rotation_step_rad is None
            else float(rotation_step_rad)
        )
        if not 0 < step_rad <= np.pi:
            raise ValueError("Invalid angular step")
        self.rotation_step = step_rad
        self.observer = observer
        self.servo = servo

        self.chain = RigidChain()
        self.frames: dict[tuple[str, str], PartFrame] = {}
        self.part_priors: dict[tuple[str, str], object] = {}
        self.masks: dict[str, list[np.ndarray]] = {}
        self.obstacles: dict[str, PartFrame | CylinderObstacle] = {}
        self.pending_memory: list = []
        self.avoid: tuple[str, ...] = ()

    def _result(self, ok: bool, error: str | None = None) -> ExecResult:
        res = ExecResult(ok, error)
        if not ok and self.strict:
            raise ExecutionError(error or "Primitive failed")
        return res

    def clear_margin_of(self, part: PartFrame) -> float:
        prior = self.part_priors.get((part.obj, part.part))
        return float(prior.clear_margin_m) if prior is not None else self.clear_margin

    def width_margin_of(self, part: PartFrame) -> float:
        prior = self.part_priors.get((part.obj, part.part))
        return float(prior.width_margin_m) if prior is not None else self.width_margin

    def template_of(self, part: PartFrame) -> np.ndarray:
        prior = self.part_priors.get((part.obj, part.part))
        if prior is None:
            return np.eye(4)
        return checked_pose(np.asarray(prior.T_part_from_tcp_template, dtype=float))

    def _camera_horizontal_axis(self) -> np.ndarray:
        if not self.views:
            return np.array([0.0, 1.0, 0.0], dtype=float)
        view_z = self.views[0].T_world_from_cam_cv[:3, 2]
        horiz = view_z - float(view_z @ self.table_normal) * self.table_normal
        norm = float(np.linalg.norm(horiz))
        return horiz / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=float)

    def survey(self, objs: list[str] | tuple[str, ...], *, obs_arm: Arm = "right"):
        """Aim observation wrist toward segmented RGB objects and cache calibrated stereo views."""
        if self.vision is None:
            raise RuntimeError("Live survey requires a VisionClient")
        head = self.adapter.get_rgb_observations()[self.config["cameras"]["head"]]
        boxes = np.asarray([self.vision.segment(head.rgb, obj)["bbox"] for obj in objs], dtype=float)
        aim_uv = tuple(boxes.reshape(-1, 2).mean(axis=0).tolist())
        self.views = self.adapter.capture_multi_view(obs_arm, target_uv=aim_uv, table_z=self.table_z)
        self.masks.clear()
        self.obstacles.clear()
        return self.views

    def _ensure_object_masks(self, obj: str, arm: Arm) -> list[np.ndarray]:
        if obj in self.masks:
            return self.masks[obj]
        if not self.views:
            obs_arm: Arm = "right" if arm == "left" else "left"
            self.survey([obj], obs_arm=obs_arm)
        (masks,) = segment_scene(
            self.vision,
            self.views,
            [obj],
            self.table_z,
            self.out_dir,
            self.report,
            confirmed=list(self.masks.values()),
        )
        self.masks[obj] = masks
        cyls = project_masks_to_table_cylinders({obj: masks[0]}, self.views[0], self.table_plane)
        if cyls:
            self.obstacles[obj] = cyls[0]
        return masks

    def commit_memory(self, *, task_success: bool) -> bool:
        if self.memory is None or not self.pending_memory:
            return False
        committed = self.memory.commit(self.pending_memory, task_success=task_success)
        if committed:
            self.pending_memory.clear()
        return committed

    def frame(
        self,
        obj: str,
        part: str,
        arm: Arm = "right",
        task_dir_hint=None,
        avoid_parts: list[PartFrame] | None = None,
        alpha_u: float = 0.0,
        local_offset_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        archetype: str | None = None,
        part_desc: str = "",
    ) -> PartFrame:
        """Bind a 6-DoF PartFrame and pure-RGB PartScale via Vision+Memory (or manual specs)."""
        if self.vision is not None and self.memory is not None:
            masks = self._ensure_object_masks(obj, arm)
            arch_name = archetype or resolve_archetype_name(
                part, self.config, has_task_dir=task_dir_hint is not None
            )
            extra_obs = [
                pair[0] for name, pair in self.masks.items() if name != obj and name in self.avoid
            ]
            pairs, entry, _ = bind_part(
                self.memory,
                obj,
                part,
                arch_name,
                self.vision,
                self.vlm,
                self.views,
                masks,
                self.table_plane,
                cfg=self.config,
                description=part_desc,
                task_dir_hint=task_dir_hint,
                avoid_parts=avoid_parts or (),
                extra_obstacles=extra_obs,
                out=self.out_dir,
                report=self.report,
            )
            self.pending_memory.append(entry)
            self.part_priors[obj, part] = entry.archetype
            xyz = np.stack([p.xyz for p in pairs])
            fallback = (
                self._camera_horizontal_axis() if task_dir_hint is None else np.asarray(task_dir_hint, float)
            )
            if fallback.shape == (2,):
                fallback = self._camera_horizontal_axis()
            T = build_local_frame(
                xyz[0],
                xyz[1],
                table_normal=self.table_normal,
                fallback_axis=fallback,
                p3=xyz[2] if len(xyz) > 2 else None,
            )
            scale = estimate_part_scale_rgb(
                T, xyz[0], xyz[1], self.views, masks, self.table_plane
            )
            # Apply dimensionless physical residuals stored in PartMemory + call-site offsets.
            delta_uvw, res_rpy = entry.archetype.metric_offset(scale)
            total_uvw = delta_uvw + np.array([float(alpha_u) * scale.L, 0.0, 0.0], dtype=float)
            T[:3, 3] += T[:3, :3] @ total_uvw
            if part == "base":
                signed = float(self.table_normal @ T[:3, 3] + self.table_plane[1])
                T[:3, 3] -= self.table_normal * signed
            total_rpy = tuple(float(a + b) for a, b in zip(res_rpy, local_offset_rpy))
            if any(abs(a) > 1e-12 for a in total_rpy):
                T[:3, :3] = T[:3, :3] @ Rotation.from_euler("xyz", total_rpy).as_matrix()
            frame = PartFrame(
                obj,
                part,
                T,
                scale,
                xyz,
                tuple(float(p.diagnostics["reprojection_px"]) for p in pairs),
                tuple(float(p.diagnostics["angle_deg"]) for p in pairs),
            )
            self.frames[obj, part] = frame
            return frame

        # Legacy Phase 2 manual pixel binding path.
        if avoid_parts:
            raise NotImplementedError("Manual mode requires live vision masks for avoid_parts")
        spec = self.parts[obj, part]
        pixels = [spec.p1, spec.p2]
        if spec.p3 is not None:
            pixels.append(spec.p3)
        samples = [triangulate_checked(list(zip(self.views, pair, strict=True))) for pair in pixels]
        xyz = np.stack([sample[0] for sample in samples])
        T = build_local_frame(
            *xyz[:2],
            table_normal=self.table_normal,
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
                if guard.interrupt is None:
                    return self._result(False, event.event_type)
                raise
            if not result.ok:
                return self._result(False, result.error)
        tcp = goal if src == "ee" else self.chain.tcp_goal(arm, src, goal)
        if self.avoid and not self.clear_path(self.adapter.get_ee_pose(arm), tcp, self.avoid):
            return self._result(False, "OBSTACLE_BLOCKED")
        status = self.adapter.move_ee_pose(arm, tcp, compliant=compliant)
        if not status["reached"]:
            if getattr(self.adapter, "ended", False) is True:
                return ExecResult(True)
            return self._result(False, f"TCP failed: {status}, goal={tcp.tolist()}")
        if self.observer:
            self.observer(arm, src, goal, tcp)
        return ExecResult(True)

    def clear_path(self, start, end, names, padding=None):
        """Conservative TCP corridor against RGB-measured vertical bounding cylinders."""
        pad = self.obstacle_padding if padding is None else float(padding)
        a = start[:3, 3]
        v = end[:3, 3] - a
        for name in names:
            if name not in self.obstacles:
                return False
            obs = self.obstacles[name]
            if isinstance(obs, CylinderObstacle):
                c_xy = obs.center_xy
                radius = obs.radius_m
                z_top = obs.z_max
            else:
                c_xy = obs.T[:2, 3]
                radius = obs.scale.W / 2.0
                z_top = obs.T[2, 3] + obs.scale.h_top
            t = np.clip((c_xy - a[:2]) @ v[:2] / max(float(v[:2] @ v[:2]), 1e-12), 0.0, 1.0)
            if (
                np.linalg.norm(a[:2] + t * v[:2] - c_xy) < pad + radius
                and min(a[2], a[2] + v[2]) < z_top + pad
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
        *,
        keep_orientation: bool = False,
        clearance_m: float | None = None,
    ) -> ExecResult:
        if src == "ee" and dst.scale.W > self.max_width:
            return self._result(False, "INFEASIBLE_WIDTH")
        if avoid_objs is not None:
            for k in avoid_objs:
                if k not in self.obstacles and self.vision is not None and self.views:
                    self._ensure_object_masks(k, arm)
            if any(k not in self.obstacles for k in avoid_objs):
                return self._result(False, "NO_OBSTACLE_MASKS")
            self.avoid = tuple(avoid_objs)

        margin = self.clear_margin_of(dst) if clearance_m is None else float(clearance_m)
        if rel_pose is None:
            if keep_orientation and isinstance(src, PartFrame):
                goal = self.current(src, arm).copy()
                standoff = (src.scale.H + self.clear_margin_of(src)) if clearance_m is None else margin
                goal[:3, 3] = dst.T[:3, 3] + self.table_normal * standoff
            else:
                rel_pose = self.template_of(dst).copy()
                rel_pose[2, 3] += dst.scale.h_top + margin
                goal = dst.T @ checked_pose(rel_pose)
        else:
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
                if getattr(self.adapter, "ended", False) is True:
                    return ExecResult(True)
                waypoint = start.copy()
                waypoint[:3, 3] += a * (goal[:3, 3] - start[:3, 3])
                waypoint[:3, :3] = Rotation.from_rotvec(a * diff).as_matrix() @ start[:3, :3]
                result = self._move(src, waypoint, arm, guard=guard)
                if not result.ok:
                    return result

        if visual_servo and self.servo:
            for _ in range(2):
                cam, expected, observed = self.servo(src, dst, goal, arm)
                if observed is None:
                    return self._result(False, "MISSING_ANCHOR")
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
        *,
        step_size: float | None = None,
        hold_steps: int = 0,
        live_ref: bool = True,
    ) -> ExecResult:
        start = self.current(src, arm)
        ref = ref_frame.T
        if live_ref and isinstance(src, PartFrame) and src.obj == ref_frame.obj:
            ref = self.chain.world_effector(arm, ref_frame, self.adapter.get_ee_pose(arm))
        default_step = 0.008 if motion.kind == "translate" else self.rotation_step
        step = default_step if step_size is None else float(step_size)
        if step <= 0:
            raise ValueError("step_size must be positive")
        N = max(1, int(np.ceil(abs(motion.amount) / step))) if abs(motion.amount) > 1e-12 else 0
        for i in range(1, N + 1):
            if getattr(self.adapter, "ended", False) is True:
                return ExecResult(True)
            result = self._move(src, local_motion(start, ref, motion, i / N), arm, compliant, guard)
            if not result.ok:
                return result
        if hold_steps > 0:
            has_joints = hasattr(self.adapter, "joints") and hasattr(self.adapter, "command_joints")
            q = self.adapter.joints(arm) if has_joints else None
            for _ in range(int(hold_steps)):
                if getattr(self.adapter, "ended", False) is True:
                    break
                if guard is not None:
                    try:
                        res = guard.poll()
                    except RuntimeInterrupt as event:
                        if guard.interrupt is None:
                            return self._result(False, event.event_type)
                        raise
                    if not res.ok:
                        return self._result(False, res.error)
                if has_joints:
                    self.adapter.command_joints(arm, q)
                else:
                    self.adapter.move_ee_pose(arm, self.adapter.get_ee_pose(arm), compliant=compliant)
        return ExecResult(True)

    def grip(self, action, arm: Arm = "right", target_part: PartFrame | None = None) -> ExecResult:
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
                else min(self.max_width, target_part.scale.W + self.width_margin_of(target_part))
            )
        else:
            width = float(action)
        status = self.adapter.set_gripper(arm, width)
        if status["status"] != "commanded":
            return self._result(False, status["status"])
        if action == "close":
            if status["width_m"] < 0.003:
                self.chain.release(arm)
                return self._result(False, "EMPTY_GRASP")
            self.chain.lock(arm, target_part, self.adapter.get_ee_pose(arm))
        elif width > 0:
            self.chain.release(arm)
        return ExecResult(True)
