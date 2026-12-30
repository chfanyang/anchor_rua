"""Frozen universal 4-primitive executor with open-loop Scene3D context and 2.5D avoidance.

No simulator imports and no task/object-specific hardcoding.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from queue import Empty

import numpy as np
from scipy.spatial.transform import Rotation

from .config import load_config, resolve_archetype_name, table_plane_from_config
from .part_binding import bind_part
from .part_geometry import build_obstacle_cylinders
from .perception_base import PerceptionProvider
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
from .types import (
    ARMS,
    Arm,
    CylinderObstacle,
    ExecResult,
    MotionSpec,
    ObstacleCylinder,
    PartFrame,
    Scene3D,
    checked_pose,
)

# Canonical grasp TCP orientation in a part frame:
#   TCP +X aligns with -w (fingers point into part along approach direction)
#   TCP +Y aligns with +v (jaws close along v)
#   TCP +Z aligns with +u (right-handed: (-w) x v = u)
_CANONICAL_TCP_IN_PART = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_SPEED_STEPS = {
    "slow": (0.005, np.deg2rad(1.2)),
    "normal": (0.009, np.deg2rad(3.0)),
    "fast": (0.015, np.deg2rad(5.0)),
}


@dataclass(frozen=True)
class PartObservations:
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
    """Optional per-waypoint guard (kept for backward compatibility)."""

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


def _rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(Rotation.from_matrix(R1.T @ R2).magnitude())


def _seg_circle_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[float, float]:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(a - c)), 0.0
    t = float(np.clip(((c - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - c)), t


def plan_25d_transition(
    start_xyz: np.ndarray,
    wp2_xyz: np.ndarray,
    cylinders: Sequence[ObstacleCylinder],
    *,
    table_z: float,
    held_radius: float = 0.0,
    arm_padding: float = 0.032,
    lift_clearance: float = 0.045,
    max_lift_z: float | None = None,
) -> tuple[float, list[np.ndarray], list[dict]]:
    """Compute cruise height and optional XY tangent detour waypoints around 2.5D cylinders.

    Short obstacles along the XY path raise the cruise plane z_cruise; tall or no-fly
    obstacles trigger an XY tangent detour waypoint around the inflated cylinder.
    """
    z_cap = (table_z + 0.23) if max_lift_z is None else float(max_lift_z)
    base_z = max(float(start_xyz[2]), float(wp2_xyz[2]), table_z + 0.11)
    z_cruise = min(base_z + 0.02, max(base_z, z_cap))
    inflate = float(held_radius) + float(arm_padding)

    a = np.asarray(start_xyz[:2], dtype=np.float64)
    b = np.asarray(wp2_xyz[:2], dtype=np.float64)
    events: list[dict] = []
    tall_blockers: list[tuple[ObstacleCylinder, float]] = []

    for cyl in cylinders:
        r_eff = cyl.radius + inflate
        dist, t = _seg_circle_distance(a, b, cyl.center_xy)
        # Ignore obstacles only touching the exact start or end point horizontally.
        if dist >= r_eff:
            continue
        if np.linalg.norm(a - cyl.center_xy) < r_eff * 0.85 or np.linalg.norm(b - cyl.center_xy) < r_eff * 0.85:
            continue
        needed_z = cyl.z_top + lift_clearance
        if (not cyl.no_fly) and needed_z <= z_cap:
            if needed_z > z_cruise:
                z_cruise = needed_z
            events.append({"kind": "lift_over", "obstacle": cyl.name, "z_cruise": round(z_cruise, 4)})
        else:
            tall_blockers.append((cyl, t))

    detour_xy: list[np.ndarray] = []
    if tall_blockers:
        tall_blockers.sort(key=lambda pair: pair[1])
        # Pick the primary blocking tall cylinder and route via its shorter clear tangent side.
        cyl = tall_blockers[0][0]
        r_clear = cyl.radius + inflate + 0.02
        ab = b - a
        ab_norm = float(np.linalg.norm(ab))
        if ab_norm > 1e-6:
            perp = np.array([-ab[1], ab[0]], dtype=np.float64) / ab_norm
            cand_plus = cyl.center_xy + r_clear * perp
            cand_minus = cyl.center_xy - r_clear * perp

            def _score_side(pt):
                # Prefer shorter path and keep within table/arm workspace (y >= -0.38, |x| <= 0.58).
                penalty = 0.0
                if pt[1] < -0.38:
                    penalty += 1.0 + (-0.38 - pt[1]) * 5.0
                if abs(pt[0]) > 0.58:
                    penalty += 1.0 + (abs(pt[0]) - 0.58) * 5.0
                for other, _ in tall_blockers[1:]:
                    if np.linalg.norm(pt - other.center_xy) < other.radius + inflate:
                        penalty += 0.8
                return float(np.linalg.norm(pt - a) + np.linalg.norm(b - pt)) + penalty

            chosen = cand_plus if _score_side(cand_plus) <= _score_side(cand_minus) else cand_minus
            detour_xy.append(chosen)
            events.append(
                {
                    "kind": "xy_detour",
                    "obstacle": cyl.name,
                    "detour_xy": [round(float(chosen[0]), 4), round(float(chosen[1]), 4)],
                }
            )

    return float(z_cruise), detour_xy, events


class PrimitiveExecutor:
    """Frozen 4-primitive API: perceive, align, drive, grip (+ return_home)."""

    def __init__(
        self,
        adapter,
        provider: PerceptionProvider | None = None,
        manual_parts=None,
        *,
        views=None,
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
        # Backward compatibility: legacy callers passed `views` as 2nd positional arg.
        if provider is not None and not isinstance(provider, PerceptionProvider):
            if views is None:
                views = provider
            provider = None

        self.config = config if config is not None else load_config()
        tp_n, tp_d = table_plane_from_config(self.config)
        self.table_normal = tp_n
        self.table_z = float(-tp_d) if table_z is None else float(table_z)
        self.table_plane = (self.table_normal, -self.table_z)

        grip_cfg = self.config["gripper"]
        self.adapter = adapter
        self.provider: PerceptionProvider | None = provider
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

        # Open-loop Scene3D context & dual-arm runtime state.
        self.scene: Scene3D | None = None
        self._active_arm: Arm | None = None
        self._home_tcp_xy: dict[Arm, np.ndarray] = {}
        self._grasp_frame: dict[Arm, PartFrame] = {}
        self._held_instance_id: dict[Arm, int | None] = {}
        self._held_swept_radius: dict[Arm, float] = {}
        self.avoidance_events: list[dict] = []
        self.perceive_calls: int = 0

    def _result(self, ok: bool, error: str | None = None) -> ExecResult:
        res = ExecResult(ok, error)
        if not ok and self.strict:
            raise ExecutionError(error or "Primitive failed")
        return res

    def perceive(self, target_categories: Sequence[str] | None = None) -> Scene3D:
        """Capture one open-loop Scene3D snapshot. Forbidden while holding any object."""
        if self.provider is None:
            raise RuntimeError("perceive() requires a PerceptionProvider")
        if any(self.chain.held(a) for a in ARMS):
            raise RuntimeError("Open-loop contract violation: perceive() forbidden while holding an object")
        scene = self.provider.perceive_scene(target_categories=target_categories)
        self.scene = scene
        self.table_z = float(scene.table_z)
        self.table_plane = (self.table_normal, -self.table_z)
        self.perceive_calls += 1
        return scene

    def _ensure_home_tcp_xy(self):
        if self._home_tcp_xy:
            return
        for arm in ARMS:
            try:
                pose = self.adapter.get_ee_pose(arm)
                self._home_tcp_xy[arm] = np.asarray(pose[:2, 3], dtype=np.float64)
            except Exception:
                self._home_tcp_xy[arm] = np.array([-0.3 if arm == "left" else 0.3, -0.35], dtype=np.float64)

    def _resolve_arm(self, src, target_pos: np.ndarray | None = None, arm: Arm | None = None) -> Arm:
        if arm is not None:
            self._active_arm = arm
            return arm
        if isinstance(src, PartFrame):
            for a in ARMS:
                if self.chain.held(a) and self.chain._slots[a].obj == src.obj:
                    self._active_arm = a
                    return a
        if src == "ee" and target_pos is not None:
            if self.scene is None:
                self._active_arm = "right"
                return "right"
            self._ensure_home_tcp_xy()
            free_arms = [a for a in ARMS if not self.chain.held(a)]
            candidates = free_arms if free_arms else list(ARMS)
            xy = np.asarray(target_pos, dtype=np.float64).reshape(-1)[:2]
            best = min(candidates, key=lambda a: float(np.linalg.norm(self._home_tcp_xy[a] - xy)))
            self._active_arm = best
            return best
        if self._active_arm is not None:
            return self._active_arm
        return "right"

    def _ensure_chain_part(self, arm: Arm, part: PartFrame):
        if not self.chain.held(arm):
            return
        slot = self.chain._slots[arm]
        if slot.obj == part.obj and part.part not in slot.effector_from_grasp:
            grasp = self._grasp_frame.get(arm)
            if grasp is not None:
                slot.effector_from_grasp[part.part] = np.linalg.inv(checked_pose(part.T)) @ checked_pose(grasp.T)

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

    def _estimate_swept_radius(self, target_part: PartFrame) -> float:
        if self.scene is None or target_part.instance_id is None:
            return max(0.025, 0.5 * max(target_part.length, target_part.width))
        for obj in self.scene.objects:
            if obj.instance_id == target_part.instance_id and len(obj.points_xyz) > 0:
                d = np.linalg.norm(obj.points_xyz[:, :2] - target_part.pos[:2], axis=1)
                return float(np.clip(np.percentile(d, 95.0), 0.02, 0.12))
        return max(0.025, 0.5 * max(target_part.length, target_part.width))

    def _call_move_ee(self, arm: Arm, tcp: np.ndarray, *, compliant: bool = False, final: bool = True) -> dict:
        if final or self.scene is None:
            return self.adapter.move_ee_pose(arm, tcp, compliant=compliant)
        return self.adapter.move_ee_pose(arm, tcp, compliant=compliant, tol_pos=0.009, tol_ang=0.045)

    def _move(self, src, goal, arm, compliant=False, guard=None, *, final: bool = True):
        if guard is not None:
            try:
                result = guard.poll()
            except RuntimeInterrupt as event:
                if guard.interrupt is None:
                    return self._result(False, event.event_type)
                raise
            if not result.ok:
                return self._result(False, result.error)
        if isinstance(src, PartFrame):
            self._ensure_chain_part(arm, src)
        tcp = goal if src == "ee" else self.chain.tcp_goal(arm, src, goal)
        if self.avoid and not self.clear_path(self.adapter.get_ee_pose(arm), tcp, self.avoid):
            return self._result(False, "OBSTACLE_BLOCKED")
        status = self._call_move_ee(arm, tcp, compliant=compliant, final=final)
        if not status["reached"]:
            if getattr(self.adapter, "ended", False) is True:
                return ExecResult(True)
            return self._result(False, f"TCP failed: {status}, goal={tcp.tolist()}")
        if self.observer:
            self.observer(arm, src, goal, tcp)
        return ExecResult(True)

    def _move_tcp_interpolated(
        self,
        arm: Arm,
        start_tcp: np.ndarray,
        end_tcp: np.ndarray,
        *,
        step_pos: float = 0.014,
        step_ang: float = np.deg2rad(5.0),
        final: bool = True,
    ) -> ExecResult:
        """Linear translation + synchronous SLERP rotation in TCP space."""
        pos_dist = float(np.linalg.norm(end_tcp[:3, 3] - start_tcp[:3, 3]))
        diff_vec = Rotation.from_matrix(end_tcp[:3, :3] @ start_tcp[:3, :3].T).as_rotvec()
        ang_dist = float(np.linalg.norm(diff_vec))
        n = max(1, int(np.ceil(pos_dist / step_pos)), int(np.ceil(ang_dist / step_ang)))
        for idx, alpha in enumerate(np.linspace(0.0, 1.0, n + 1)[1:], 1):
            if getattr(self.adapter, "ended", False) is True:
                return ExecResult(True)
            wp = start_tcp.copy()
            wp[:3, 3] = start_tcp[:3, 3] + alpha * (end_tcp[:3, 3] - start_tcp[:3, 3])
            wp[:3, :3] = Rotation.from_rotvec(alpha * diff_vec).as_matrix() @ start_tcp[:3, :3]
            is_last = final and (idx == n)
            status = self._call_move_ee(arm, wp, final=is_last)
            if not status["reached"]:
                if getattr(self.adapter, "ended", False) is True:
                    return ExecResult(True)
                return self._result(False, f"TCP failed at step {idx}/{n}: {status}")
        return ExecResult(True)

    def current(self, src, arm: Arm | None = None):
        resolved = self._resolve_arm(src, arm=arm)
        tcp = self.adapter.get_ee_pose(resolved)
        if src == "ee":
            return tcp
        self._ensure_chain_part(resolved, src)
        return self.chain.world_effector(resolved, src, tcp)

    def clear_path(self, start, end, names, padding=None):
        """Conservative TCP corridor against measured vertical bounding cylinders."""
        pad = self.obstacle_padding if padding is None else float(padding)
        a = start[:3, 3]
        v = end[:3, 3] - a
        for name in names:
            if name not in self.obstacles:
                return False
            obs = self.obstacles[name]
            if isinstance(obs, CylinderObstacle):
                c_xy, radius, z_top = obs.center_xy, obs.radius_m, obs.z_max
            elif isinstance(obs, ObstacleCylinder):
                c_xy, radius, z_top = obs.center_xy, obs.radius, obs.z_top
            else:
                c_xy = obs.T[:2, 3]
                radius = obs.width / 2.0
                z_top = obs.top_z
            t = np.clip((c_xy - a[:2]) @ v[:2] / max(float(v[:2] @ v[:2]), 1e-12), 0.0, 1.0)
            if (
                np.linalg.norm(a[:2] + t * v[:2] - c_xy) < pad + radius
                and min(a[2], a[2] + v[2]) < z_top + pad
            ):
                return False
        return True

    def _compute_align_goal_tcp(
        self,
        src,
        dst: PartFrame,
        arm: Arm,
        *,
        tilt: MotionSpec | None = None,
        clearance: str | float = "contact",
        approach_axis: str = "w",
        rel_pose: np.ndarray | None = None,
        keep_orientation: bool = False,
        clearance_m: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_tcp_goal, approach_vec_world) resolving symmetry, memory residuals, and tilt."""
        cur_tcp = self.adapter.get_ee_pose(arm)
        ax_idx = "uvw".index(approach_axis)
        approach_vec = dst.T[:3, ax_idx].copy()

        # Legacy rel_pose path.
        if rel_pose is not None:
            goal = dst.T @ checked_pose(rel_pose)
            if src == "ee":
                return goal, approach_vec
            self._ensure_chain_part(arm, src)
            return self.chain.tcp_goal(arm, src, goal), approach_vec

        if src == "ee":
            # Choose TCP orientation in dst frame according to dst.symmetry.
            R_base = dst.T[:3, :3] @ _CANONICAL_TCP_IN_PART
            if dst.symmetry == "axial_w":
                # Sample yaw around dst.+w to minimize wrist twist from current TCP pose.
                best_R = R_base
                best_ang = np.inf
                for yaw in np.linspace(-np.pi, np.pi, 36, endpoint=False):
                    R_cand = dst.T[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix() @ _CANONICAL_TCP_IN_PART
                    ang = _rot_angle(cur_tcp[:3, :3], R_cand)
                    if ang < best_ang:
                        best_ang = ang
                        best_R = R_cand
                R_tcp = best_R
            elif dst.symmetry == "flip_180":
                R0 = R_base
                R1 = dst.T[:3, :3] @ Rotation.from_euler("z", np.pi).as_matrix() @ _CANONICAL_TCP_IN_PART
                R_tcp = R0 if _rot_angle(cur_tcp[:3, :3], R0) <= _rot_angle(cur_tcp[:3, :3], R1) else R1
            else:
                R_tcp = R_base

            if clearance_m is not None:
                offset = float(clearance_m)
            elif isinstance(clearance, (int, float)):
                offset = float(clearance)
            elif clearance == "hover":
                offset = dst.h_top + self.clear_margin_of(dst)
            else:
                offset = 0.0

            T_goal = np.eye(4, dtype=np.float64)
            T_goal[:3, :3] = R_tcp
            T_goal[:3, 3] = dst.pos + offset * approach_vec
            return T_goal, approach_vec

        # Held PartFrame alignment to dst.
        self._ensure_chain_part(arm, src)
        eff_from_tcp = self.chain.effector_from_tcp(arm, src)
        cur_src = self.chain.world_effector(arm, src, cur_tcp)

        if keep_orientation:
            R_part = cur_src[:3, :3].copy()
        elif dst.symmetry == "axial_w":
            # Align +w to dst.+w while preserving src's current horizontal heading (no random yaw).
            w_dst = dst.T[:3, 2]
            u_proj = cur_src[:3, 0] - float(np.dot(cur_src[:3, 0], w_dst)) * w_dst
            if np.linalg.norm(u_proj) < 1e-6:
                u_proj = dst.T[:3, 0]
            u_dst = u_proj / float(np.linalg.norm(u_proj))
            v_dst = np.cross(w_dst, u_dst)
            v_dst = v_dst / max(float(np.linalg.norm(v_dst)), 1e-12)
            R_part = np.column_stack((u_dst, v_dst, w_dst))
        elif src.symmetry == "flip_180" or dst.symmetry == "flip_180":
            # Test 0 and 180 deg around +u (keeps +u aligned while allowing entry from either face).
            R0 = dst.T[:3, :3]
            R1 = dst.T[:3, :3] @ Rotation.from_euler("x", np.pi).as_matrix()
            R_tcp0 = R0 @ eff_from_tcp[:3, :3]
            R_tcp1 = R1 @ eff_from_tcp[:3, :3]
            R_part = R0 if _rot_angle(cur_tcp[:3, :3], R_tcp0) <= _rot_angle(cur_tcp[:3, :3], R_tcp1) else R1
        else:
            R_part = dst.T[:3, :3].copy()

        # Apply optional PartMemory dimensionless residual if available.
        prior = self.part_priors.get((dst.obj, dst.part))
        pos_offset = np.zeros(3, dtype=np.float64)
        if prior is not None and hasattr(prior, "metric_offset"):
            from .types import PartScale

            sc = dst.scale if isinstance(dst.scale, PartScale) else PartScale(dst.length, dst.width, dst.height, 0.0)
            duvw, drpy = prior.metric_offset(sc)
            pos_offset = R_part @ np.asarray(duvw, dtype=np.float64)
            if any(abs(a) > 1e-12 for a in drpy):
                R_part = R_part @ Rotation.from_euler("xyz", drpy).as_matrix()

        # Apply optional relative tilt rotation in the aligned part frame.
        if tilt is not None:
            if isinstance(tilt, MotionSpec):
                t_axis = np.zeros(3, dtype=np.float64)
                t_axis["uvw".index(tilt.axis)] = 1.0
                R_part = R_part @ Rotation.from_rotvec(t_axis * tilt.amount).as_matrix()
            else:
                R_part = R_part @ Rotation.from_euler("y", float(tilt)).as_matrix()

        if clearance_m is not None:
            offset = float(clearance_m)
        elif isinstance(clearance, (int, float)):
            offset = float(clearance)
        elif clearance == "hover":
            offset = max(0.04, 0.5 * src.length + self.clear_margin_of(src))
        else:
            offset = 0.0

        T_part_goal = np.eye(4, dtype=np.float64)
        T_part_goal[:3, :3] = R_part
        T_part_goal[:3, 3] = dst.pos + pos_offset + offset * approach_vec
        return self.chain.tcp_goal(arm, src, T_part_goal), approach_vec

    def align(
        self,
        src,
        dst: PartFrame,
        rel_pose=None,
        arm: Arm | None = None,
        avoid_objs=None,
        visual_servo=True,
        guard: ReprojectionGuard | None = None,
        *,
        tilt: MotionSpec | None = None,
        clearance: str | float = "contact",
        approach_axis: str = "w",
        approach_dist: float | None = None,
        keep_orientation: bool = False,
        clearance_m: float | None = None,
    ) -> ExecResult:
        """Align EE or held PartFrame to dst with symmetry resolution and 3-stage 2.5D avoidance."""
        if not dst.valid:
            return self._result(False, "INVALID_PART_FRAME")
        if src == "ee" and dst.width > self.max_width:
            return self._result(False, "INFEASIBLE_WIDTH")

        resolved_arm = self._resolve_arm(src, dst.pos, arm=arm)

        # Legacy manual/vision obstacle mask check.
        if avoid_objs is not None:
            for k in avoid_objs:
                if k not in self.obstacles and self.vision is not None and self.views:
                    self._ensure_object_masks(k, resolved_arm)
            if any(k not in self.obstacles for k in avoid_objs):
                return self._result(False, "NO_OBSTACLE_MASKS")
            self.avoid = tuple(avoid_objs)

        # Legacy single-path behavior when no Scene3D is active (preserves Phase 2/3 tests).
        if self.scene is None and tilt is None and approach_dist is None:
            margin = self.clear_margin_of(dst) if clearance_m is None else float(clearance_m)
            if rel_pose is None:
                if keep_orientation and isinstance(src, PartFrame):
                    goal = self.current(src, resolved_arm).copy()
                    standoff = (src.height + self.clear_margin_of(src)) if clearance_m is None else margin
                    goal[:3, 3] = dst.T[:3, 3] + self.table_normal * standoff
                else:
                    rp = self.template_of(dst).copy()
                    rp[2, 3] += dst.h_top + margin
                    goal = dst.T @ checked_pose(rp)
            else:
                goal = dst.T @ checked_pose(rel_pose)

            if src == "ee":
                res = self._move(src, goal, resolved_arm, guard=guard, final=True)
                if not res.ok:
                    return res
            else:
                start = self.current(src, resolved_arm)
                n_steps = max(1, int(np.ceil(np.linalg.norm(goal[:3, 3] - start[:3, 3]) / 0.009)))
                diff = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
                n_steps = max(n_steps, int(np.ceil(np.linalg.norm(diff) / self.rotation_step)))
                for a in np.linspace(0.0, 1.0, n_steps + 1)[1:]:
                    if getattr(self.adapter, "ended", False) is True:
                        return ExecResult(True)
                    wp = start.copy()
                    wp[:3, 3] += a * (goal[:3, 3] - start[:3, 3])
                    wp[:3, :3] = Rotation.from_rotvec(a * diff).as_matrix() @ start[:3, :3]
                    res = self._move(src, wp, resolved_arm, guard=guard, final=(a >= 1.0))
                    if not res.ok:
                        return res
            if visual_servo and self.servo:
                for _ in range(2):
                    cam, expected, observed = self.servo(src, dst, goal, resolved_arm)
                    if observed is None:
                        return self._result(False, "MISSING_ANCHOR")
                    if np.linalg.norm(np.subtract(expected, observed)) < 1.0:
                        break
                    current = self.current(src, resolved_arm)
                    z = project_3d_to_2d(current[:3, 3], cam)[2]
                    delta = compute_visual_servo_delta(expected, observed, z, cam)
                    current[:3, 3] += delta
                    res = self._move(src, current, resolved_arm, guard=guard, final=True)
                    if not res.ok:
                        return res
            return ExecResult(True)

        T_tcp_goal, approach_vec = self._compute_align_goal_tcp(
            src,
            dst,
            resolved_arm,
            tilt=tilt,
            clearance=clearance,
            approach_axis=approach_axis,
            rel_pose=rel_pose,
            keep_orientation=keep_orientation,
            clearance_m=clearance_m,
        )

        # Default approach distance along +approach_axis before straight final entry.
        if approach_dist is None:
            if src == "ee":
                approach_dist = min(0.085, max(0.045, dst.h_top + 0.025))
            else:
                approach_dist = 0.035
        approach_dist = max(0.0, float(approach_dist))

        T_start = self.adapter.get_ee_pose(resolved_arm)
        T_tcp_wp2 = T_tcp_goal.copy()
        T_tcp_wp2[:3, 3] = T_tcp_goal[:3, 3] + approach_dist * approach_vec

        # Derive 2.5D obstacle cylinders from Scene3D (excluding held object & dst object).
        cylinders: list[ObstacleCylinder] = []
        if self.scene is not None:
            ignore_ids = []
            held_id = self._held_instance_id.get(resolved_arm)
            if held_id is not None:
                ignore_ids.append(held_id)
            if dst.instance_id is not None:
                ignore_ids.append(dst.instance_id)
            cylinders = build_obstacle_cylinders(self.scene, ignore_instance_ids=ignore_ids)

        held_r = self._held_swept_radius.get(resolved_arm, 0.0) if src != "ee" else 0.0
        z_cruise, detour_xy, events = plan_25d_transition(
            T_start[:3, 3],
            T_tcp_wp2[:3, 3],
            cylinders,
            table_z=self.table_z,
            held_radius=held_r,
        )
        self.avoidance_events.extend(events)

        horiz_dist = float(np.linalg.norm(T_tcp_wp2[:2, 3] - T_start[:2, 3]))
        cur = T_start.copy()
        has_avoid = len(events) > 0

        # WP1: vertical safe lift when clearing low start height or an obstacle along transit.
        if horiz_dist > 0.04 and (has_avoid or cur[2, 3] < self.table_z + 0.12) and cur[2, 3] < z_cruise - 0.015:
            wp1 = cur.copy()
            wp1[2, 3] = z_cruise
            res = self._move_tcp_interpolated(resolved_arm, cur, wp1, step_pos=0.018, final=False)
            if not res.ok:
                return res
            cur = self.adapter.get_ee_pose(resolved_arm)

        # Optional XY tangent detour around tall obstacles, with synchronous SLERP.
        for d_xy in detour_xy:
            wp_det = cur.copy()
            wp_det[:2, 3] = d_xy
            wp_det[2, 3] = z_cruise
            mid_diff = Rotation.from_matrix(T_tcp_wp2[:3, :3] @ cur[:3, :3].T).as_rotvec()
            wp_det[:3, :3] = Rotation.from_rotvec(0.5 * mid_diff).as_matrix() @ cur[:3, :3]
            res = self._move_tcp_interpolated(resolved_arm, cur, wp_det, step_pos=0.016, final=False)
            if not res.ok:
                return res
            cur = self.adapter.get_ee_pose(resolved_arm)

        # WP2: cruise to pre-approach point with synchronous SLERP to final orientation R_goal.
        if approach_dist > 1e-4:
            if has_avoid and horiz_dist > 0.04 and z_cruise > T_tcp_wp2[2, 3] + 0.03:
                wp_over = T_tcp_wp2.copy()
                wp_over[2, 3] = z_cruise
                res = self._move_tcp_interpolated(resolved_arm, cur, wp_over, step_pos=0.016, final=False)
                if not res.ok:
                    return res
                cur = self.adapter.get_ee_pose(resolved_arm)
            res = self._move_tcp_interpolated(resolved_arm, cur, T_tcp_wp2, step_pos=0.014, final=False)
            if not res.ok:
                return res
            cur = self.adapter.get_ee_pose(resolved_arm)

        # WP3: lock orientation at R_goal and enter linearly along -approach_axis to exact goal.
        res = self._move_tcp_interpolated(
            resolved_arm,
            cur,
            T_tcp_goal,
            step_pos=0.010,
            step_ang=np.deg2rad(4.0),
            final=True,
        )
        if not res.ok:
            return res

        if visual_servo and self.servo:
            for _ in range(2):
                cam, expected, observed = self.servo(src, dst, T_tcp_goal, resolved_arm)
                if observed is None:
                    return self._result(False, "MISSING_ANCHOR")
                if np.linalg.norm(np.subtract(expected, observed)) < 1.0:
                    break
                current = self.current(src, resolved_arm)
                z = project_3d_to_2d(current[:3, 3], cam)[2]
                delta = compute_visual_servo_delta(expected, observed, z, cam)
                current[:3, 3] += delta
                res = self._move(src, current, resolved_arm, guard=guard, final=True)
                if not res.ok:
                    return res
        return ExecResult(True)

    def drive(
        self,
        src,
        ref_frame: PartFrame,
        motion: MotionSpec,
        arm: Arm | None = None,
        compliant: bool = False,
        guard: ReprojectionGuard | None = None,
        *,
        speed: str = "normal",
        dwell_s: float = 0.0,
        step_size: float | None = None,
        hold_steps: int = 0,
        live_ref: bool = True,
    ) -> ExecResult:
        """Execute a smooth local translation or rotation along ref_frame's u/v/w axis."""
        resolved_arm = self._resolve_arm(src, ref_frame.pos, arm=arm)
        start = self.current(src, resolved_arm)
        ref = ref_frame.T
        if live_ref and isinstance(src, PartFrame) and src.obj == ref_frame.obj:
            self._ensure_chain_part(resolved_arm, ref_frame)
            ref = self.chain.world_effector(resolved_arm, ref_frame, self.adapter.get_ee_pose(resolved_arm))

        pos_step, ang_step = _SPEED_STEPS.get(speed, _SPEED_STEPS["normal"])
        default_step = pos_step if motion.kind == "translate" else ang_step
        step = default_step if step_size is None else float(step_size)
        if step <= 0:
            raise ValueError("step_size must be positive")
        n = max(1, int(np.ceil(abs(motion.amount) / step))) if abs(motion.amount) > 1e-12 else 0
        for i in range(1, n + 1):
            if getattr(self.adapter, "ended", False) is True:
                return ExecResult(True)
            is_last = i == n
            result = self._move(
                src, local_motion(start, ref, motion, i / n), resolved_arm, compliant, guard, final=is_last
            )
            if not result.ok:
                return result

        total_hold = int(hold_steps) + int(round(max(0.0, float(dwell_s)) * 25.0))
        if total_hold > 0:
            has_joints = hasattr(self.adapter, "joints") and hasattr(self.adapter, "command_joints")
            q = self.adapter.joints(resolved_arm) if has_joints else None
            for _ in range(total_hold):
                if getattr(self.adapter, "ended", False) is True:
                    break
                if has_joints:
                    self.adapter.command_joints(resolved_arm, q)
                else:
                    self.adapter.move_ee_pose(
                        resolved_arm, self.adapter.get_ee_pose(resolved_arm), compliant=compliant
                    )
        return ExecResult(True)

    def grip(
        self,
        action,
        target_part: PartFrame | str | None = None,
        legacy_target: PartFrame | None = None,
        *,
        arm: Arm | None = None,
    ) -> ExecResult:
        """Open or close the active arm's gripper and lock/release its RigidChain."""
        # Backward compatibility if called as grip("close", "right", target_part).
        if isinstance(target_part, str) and target_part in ARMS:
            arm = target_part
            target_part = legacy_target

        resolved_arm = self._resolve_arm(
            "ee" if action != "close" else target_part,
            target_part.pos if target_part is not None else None,
            arm=arm,
        )
        if action == "close":
            if target_part is None:
                raise ValueError("Closing requires a grasp PartFrame")
            parts = [p for p in self.frames.values() if p.obj == target_part.obj]
            self.chain.prepare(resolved_arm, target_part, parts)
            self._grasp_frame[resolved_arm] = target_part
            width = 0.0
        elif action == "open":
            width = (
                self.max_width
                if target_part is None
                else min(self.max_width, target_part.width + self.width_margin_of(target_part))
            )
        else:
            width = float(action)

        status = self.adapter.set_gripper(resolved_arm, width)
        if status["status"] != "commanded":
            return self._result(False, status["status"])

        if action == "close":
            if status["width_m"] < 0.003:
                self.chain.release(resolved_arm)
                self._grasp_frame.pop(resolved_arm, None)
                return self._result(False, "EMPTY_GRASP")
            self.chain.lock(resolved_arm, target_part, self.adapter.get_ee_pose(resolved_arm))
            self._held_instance_id[resolved_arm] = target_part.instance_id
            self._held_swept_radius[resolved_arm] = self._estimate_swept_radius(target_part)
        elif width > 0:
            self.chain.release(resolved_arm)
            self._grasp_frame.pop(resolved_arm, None)
            self._held_instance_id.pop(resolved_arm, None)
            self._held_swept_radius.pop(resolved_arm, None)
        return ExecResult(True)

    def return_home(self, arm: str = "both") -> ExecResult:
        """Open grippers and return arm(s) to initial home configuration."""
        for a in ARMS if arm == "both" else (arm,):
            self.chain.release(a)
            self._grasp_frame.pop(a, None)
            self._held_instance_id.pop(a, None)
            self._held_swept_radius.pop(a, None)
        res = self.adapter.return_home(arm=arm)
        if res.get("reached", False) or getattr(self.adapter, "ended", False) is True:
            return ExecResult(True)
        return self._result(False, str(res.get("status", "home_failed")))

    # --- Legacy Phase 2/3 vision-binding helpers preserved for backward compatibility ---

    def survey(self, objs: list[str] | tuple[str, ...], *, obs_arm: Arm = "right"):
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
