"""Thin, task-agnostic atomic RobotAPI backed by 10-seed DLS IK and SLERP pathing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from . import kinematics as kin
from .part_geometry import check_cylinder_collision, compute_detour_xy
from .perception_base import PerceptionProvider
from .rigid_chain import RigidChain
from .types import ARMS, Arm, MotionSpec, PartFrame, Scene3D, checked_pose

MAX_GRIPPER_WIDTH_M = 0.088
_SPEED_STEP_RAD = {"slow": 0.045, "normal": 0.09, "fast": 0.14}
CANONICAL_TCP_IN_PART = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)


def canonical_grasp_tcp(part: PartFrame) -> np.ndarray:
    """Map a PartFrame to canonical 4x4 TCP pose (+X=-w, +Y=+v, +Z=+u)."""
    T = checked_pose(part.T).copy()
    T[:3, :3] = T[:3, :3] @ CANONICAL_TCP_IN_PART
    return T


def local_motion(start: np.ndarray, ref: np.ndarray, motion: MotionSpec, fraction: float = 1.0) -> np.ndarray:
    """Translate along a local ref axis or orbit around its line through ref origin."""
    axis = ref[:3, "uvw".index(motion.axis)]
    amt = float(motion.amount) * float(fraction)
    out = checked_pose(start).copy()
    if motion.kind == "translate":
        out[:3, 3] = out[:3, 3] + axis * amt
    else:
        R = Rotation.from_rotvec(axis * amt).as_matrix()
        out[:3, :3], out[:3, 3] = R @ out[:3, :3], ref[:3, 3] + R @ (out[:3, 3] - ref[:3, 3])
    return out


class RobotAPI:
    """Thin atomic robot control + open-loop perception interface."""

    def __init__(self, adapter: Any, provider: PerceptionProvider | None = None, *, table_z: float = kin.TABLE_Z):
        self.adapter, self.provider, self.table_z = adapter, provider, float(table_z)
        self.scene: Scene3D | None = None
        self.chain = RigidChain()
        self.holding: dict[Arm, bool] = {"left": False, "right": False}
        self.perceive_calls = 0
        self.ik_stats: dict[str, int] = {"calls": 0, "failures": 0, "line_fallbacks": 0}
        self._home_q: dict[Arm, np.ndarray] = {}
        self._home_xy: dict[Arm, np.ndarray] = {}
        self._base_T: dict[Arm, np.ndarray] = {}

    @property
    def step_count(self) -> int:
        return int(getattr(self.adapter, "action_count", 0))

    @property
    def ended(self) -> bool:
        return bool(getattr(self.adapter, "ended", False))

    def _init_arms(self) -> None:
        if self._home_xy:
            return
        for arm in ARMS:
            try:
                tcp = checked_pose(self.adapter.get_ee_pose(arm))
                self._home_xy[arm] = tcp[:2, 3].copy()
            except Exception:
                tcp = None
                self._home_xy[arm] = np.array([-0.3 if arm == "left" else 0.3, -0.35], float)
            if hasattr(self.adapter, "joints"):
                try:
                    q = np.asarray(self.adapter.joints(arm), float)
                    self._home_q[arm] = q
                    if tcp is not None:
                        flange = tcp.copy()
                        flange[:3, 3] -= flange[:3, 0] * kin.TCP_OFFSET
                        self._base_T[arm] = flange @ np.linalg.inv(kin.fk_local(q))
                except Exception:
                    pass

    def perceive(self, target_categories: Sequence[str] | None = None) -> Scene3D:
        """Capture one open-loop Scene3D snapshot; forbidden while holding an object."""
        if self.provider is None:
            raise RuntimeError("perceive() requires a PerceptionProvider")
        if any(self.holding.values()) or any(self.chain.held(a) for a in ARMS):
            raise RuntimeError("Open-loop violation: perceive() forbidden while holding an object")
        scene = self.provider.perceive_scene(target_categories=target_categories)
        self.scene, self.table_z = scene, float(scene.table_z)
        self.perceive_calls += 1
        return scene

    def get_tcp(self, arm: Arm) -> np.ndarray:
        return checked_pose(self.adapter.get_ee_pose(arm))

    def get_joint_state(self, arm: Arm) -> dict[str, Any]:
        q = np.asarray(self.adapter.joints(arm), float) if hasattr(self.adapter, "joints") else np.zeros(6)
        w = float(np.sum(self.adapter.fingers(arm))) if hasattr(self.adapter, "fingers") else MAX_GRIPPER_WIDTH_M
        return {"q": q, "width_m": w, "opening": float(np.clip(w / MAX_GRIPPER_WIDTH_M, 0.0, 1.0)),
                "margins": kin.joint_margins(q), "min_margin": kin.min_joint_margin(q)}

    def choose_arm(self, target_xyz: Sequence[float]) -> Arm:
        self._init_arms()
        free = [a for a in ARMS if not self.holding[a] and not self.chain.held(a)]
        xy = np.asarray(target_xyz, float).reshape(-1)[:2]
        return min(free or list(ARMS), key=lambda a: float(np.linalg.norm(self._home_xy[a] - xy)))

    def solve_ik(
        self, arm: Arm, T_tcp: np.ndarray, *, allow_flip_180: bool = False,
        yaw_offsets: Sequence[float] = (), check_table: bool = True,
    ) -> kin.IKResult:
        self._init_arms()
        self.ik_stats["calls"] += 1
        q_cur = self.get_joint_state(arm)["q"]
        extra = [self._home_q[arm]] if arm in self._home_q else [np.zeros(6, float)]
        res = kin.best_solution(
            arm, checked_pose(T_tcp), q_cur, extra_seeds=extra, allow_flip_180=allow_flip_180,
            yaw_offsets=yaw_offsets, check_table=check_table, table_z=self.table_z, base_T=self._base_T.get(arm),
        )
        if not res.ok:
            self.ik_stats["failures"] += 1
        return res

    def move_tcp(
        self, arm: Arm, T_tcp: np.ndarray, *, speed: str = "normal",
        linear: bool = True, check_table: bool = True, allow_flip_180: bool = False,
    ) -> dict[str, Any]:
        target = checked_pose(T_tcp)
        if not hasattr(self.adapter, "joints") or not hasattr(self.adapter, "command_joints"):
            res = self.adapter.move_ee_pose(arm, target)
            ok = bool(res.get("reached", False))
            return {"ok": ok, "reached": ok, "path": "direct", "steps": int(res.get("steps", 1)), "error": None if ok else res.get("status")}

        q_cur = self.get_joint_state(arm)["q"]
        can_flip = bool(allow_flip_180 and not self.holding[arm] and not self.chain.held(arm))
        ik = self.solve_ik(arm, target, allow_flip_180=can_flip, check_table=check_table)
        base_T = self._base_T.get(arm)
        near = ik.pos_err_m <= 0.015 and ik.rot_err_deg <= 6.0 and (not check_table or not ik.collides)
        if not ik.ok and not near:
            return {"ok": False, "reached": False, "path": None, "steps": 0, "pos_err_m": ik.pos_err_m,
                    "rot_err_deg": ik.rot_err_deg, "min_margin": ik.min_margin,
                    "error": f"ik_unreachable({ik.pos_err_m:.4f}m,{ik.rot_err_deg:.1f}deg,col={ik.collides})"}

        goal_pose = kin.fk_tcp(arm, ik.q, base_T=base_T)
        step_rad = _SPEED_STEP_RAD.get(speed, _SPEED_STEP_RAD["normal"])
        path_kind, fb_reason = "joint", None
        ways, why = kin.line_path(arm, q_cur, goal_pose, check_table=check_table, table_z=self.table_z, base_T=base_T) if linear else ([], None)
        if linear and why is None and ways:
            path_kind, plan = "line", kin.followable_path(q_cur, ways, max_step_rad=step_rad)
        else:
            if check_table and not kin.joint_path_clear(arm, q_cur, ik.q, table_z=self.table_z, base_T=base_T):
                return {"ok": False, "reached": False, "path": None, "steps": 0, "pos_err_m": ik.pos_err_m,
                        "rot_err_deg": ik.rot_err_deg, "min_margin": ik.min_margin, "error": f"table_collision({why})"}
            if linear:
                path_kind, fb_reason = "joint_fallback", why
                self.ik_stats["line_fallbacks"] += 1
            plan = kin.followable_path(q_cur, [ik.q], max_step_rad=step_rad)

        steps = 0
        for wp in plan:
            if self.ended:
                break
            self.adapter.command_joints(arm, wp)
            steps += 1
        final_q = np.asarray(plan[-1] if plan else ik.q, float)
        for _ in range(6):
            if self.ended or float(np.max(np.abs(self.get_joint_state(arm)["q"] - final_q))) < 0.01:
                break
            self.adapter.command_joints(arm, final_q)
            steps += 1

        actual = self.get_tcp(arm)
        pos_err = float(np.linalg.norm(actual[:3, 3] - goal_pose[:3, 3]))
        rot_err = kin.rotation_error(actual[:3, :3], goal_pose[:3, :3])
        reached = pos_err <= 0.012 and rot_err <= 5.0
        out: dict[str, Any] = {
            "ok": reached, "reached": reached, "path": path_kind, "steps": steps,
            "pos_err_m": round(pos_err, 5), "rot_err_deg": round(rot_err, 2),
            "min_margin": round(kin.min_joint_margin(self.get_joint_state(arm)["q"]), 4),
            "error": None if reached else f"tracking_lag({pos_err:.4f}m,{rot_err:.1f}deg)",
        }
        if fb_reason:
            out["fallback_reason"] = fb_reason
        return out

    def move_waypoints(
        self, arm: Arm, poses: Sequence[np.ndarray], *, speed: str = "normal", linear: bool = True, check_table: bool = True,
    ) -> dict[str, Any]:
        steps, items = 0, []
        for idx, pose in enumerate(poses):
            res = self.move_tcp(arm, pose, speed=speed, linear=linear, check_table=check_table)
            steps += int(res.get("steps", 0))
            items.append(res)
            if not res["ok"]:
                return {"ok": False, "completed": idx, "total": len(poses), "steps": steps, "error": res.get("error"), "waypoints": items}
        return {"ok": True, "completed": len(poses), "total": len(poses), "steps": steps, "error": None, "waypoints": items}

    def wait_steps(self, arm: Arm, steps: int) -> int:
        if not hasattr(self.adapter, "joints") or not hasattr(self.adapter, "command_joints"):
            return 0
        q, done = self.get_joint_state(arm)["q"], 0
        for _ in range(max(0, int(steps))):
            if self.ended:
                break
            self.adapter.command_joints(arm, q)
            done += 1
        return done

    def set_gripper(self, arm: Arm, open_ratio: float, *, hold_object: bool | None = None) -> dict[str, Any]:
        ratio = float(np.clip(open_ratio, 0.0, 1.0))
        res = self.adapter.set_gripper(arm, ratio * MAX_GRIPPER_WIDTH_M)
        w = float(res.get("width_m", ratio * MAX_GRIPPER_WIDTH_M))
        self.holding[arm] = bool(hold_object) if hold_object is not None else (w > 0.004 if ratio <= 0.05 else (False if ratio >= 0.5 else self.holding[arm]))
        if not self.holding[arm]:
            self.chain.release(arm)
        return {"ok": res.get("status") != "episode_ended", "open_ratio": ratio, "width_m": round(w, 5), "holding": self.holding[arm]}

    def return_home(self, arm: Literal["left", "right", "both"] = "both") -> dict[str, Any]:
        for a in (ARMS if arm == "both" else (arm,)):
            self.set_gripper(a, 1.0, hold_object=False)
            if hasattr(self.adapter, "joints") and hasattr(self.adapter, "command_joints") and not self.ended:
                cur = self.get_tcp(a)
                if cur[2, 3] < self.table_z + 0.24:
                    for dz in (0.06, 0.04, 0.02):
                        up = cur.copy()
                        up[2, 3] += dz
                        if self.move_tcp(a, up, speed="normal", linear=True, check_table=True)["ok"]:
                            break
        return self.adapter.return_home(arm)

    def lock_part(self, arm: Arm, grasp: PartFrame, parts: Sequence[PartFrame] = ()) -> None:
        self.chain.release(arm)
        self.chain.prepare(arm, grasp, list(parts))
        self.chain.lock(arm, grasp, self.get_tcp(arm))
        self.holding[arm] = True

    def part_tcp_goal(self, arm: Arm, part: PartFrame, goal_T: np.ndarray) -> np.ndarray:
        return self.chain.tcp_goal(arm, part, checked_pose(goal_T))

    def part_world_pose(self, arm: Arm, part: PartFrame) -> np.ndarray:
        return self.chain.world_effector(arm, part, self.get_tcp(arm))

    check_cylinder_collision = staticmethod(check_cylinder_collision)
    compute_detour_xy = staticmethod(compute_detour_xy)


__all__ = [
    "CANONICAL_TCP_IN_PART",
    "MAX_GRIPPER_WIDTH_M",
    "RobotAPI",
    "canonical_grasp_tcp",
    "check_cylinder_collision",
    "compute_detour_xy",
    "local_motion",
]
