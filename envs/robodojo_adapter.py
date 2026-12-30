"""Single-environment RoboDojo EvalEnv adapter for dual ARX X5 arms."""

from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.rgb_geometry import project_3d_to_2d, ray_table_intersection
from ..core.types import ARMS, Arm, CameraFrame, checked_pose
from .base_adapter import BaseEnvAdapter

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


# ARX X5 gripper_bias in robot_config.yml. Link6 +X points along the fingers.
TCP_IN_FLANGE = np.array([0.145, 0.0, 0.0])
# Phase 1: leading inner top corners of link7/8, fully open.
TIP_OFFSETS = {
    "link7": np.array([157.57, 24.896 + 44 - 24.494417, 5.103518 - 0.24360]) / 1000,
    "link8": np.array([157.57, -24.900 - 44 + 24.494417, 5.103520 - 0.24366]) / 1000,
}


def fingertip_offsets_tcp(fingers=(0.044, 0.044)):
    return np.stack(
        [
            TIP_OFFSETS[name] - TCP_IN_FLANGE + [0, sign * (d - 0.044), 0]
            for name, sign, d in zip(("link7", "link8"), (1, -1), fingers)
        ]
    )


def flange_to_tcp(T):
    result = checked_pose(T).copy()
    result[:3, 3] += result[:3, :3] @ TCP_IN_FLANGE
    return result


def tcp_to_flange(T):
    result = checked_pose(T).copy()
    result[:3, 3] -= result[:3, :3] @ TCP_IN_FLANGE
    return result


def _pose(state, arm: Arm) -> np.ndarray:
    if arm not in ARMS:
        raise ValueError(f"Invalid arm {arm}")
    # RobotManager.get_real_endpose in a single environment at world origin.
    xyz_wxyz = np.asarray(state[f"{arm}_ee_pose"], dtype=float)
    if xyz_wxyz.shape != (7,) or not np.isfinite(xyz_wxyz).all():
        raise ValueError(f"Invalid {arm} EE pose")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(xyz_wxyz[[4, 5, 6, 3]]).as_matrix()
    T[:3, 3] = xyz_wxyz[:3]
    return T


def decode_observation(obs: dict) -> tuple[dict[str, CameraFrame], dict[Arm, np.ndarray]]:
    """Read all views and both EE poses from one synchronized get_obs call."""
    frames = {}
    for name in CAMERAS:
        view = obs["vision"][name]
        frames[name] = CameraFrame(
            name,
            np.array(view["color"], copy=True),
            np.array(view["intrinsic_matrix"], dtype=float),
            checked_pose(view["extrinsic_matrix"]) @ GL_TO_CV,
        )
    return frames, {arm: _pose(obs["state"], arm) for arm in ARMS}


class RoboDojoAdapter(BaseEnvAdapter):
    """Wrap an arx_x5 EvalEnv. One task per instance, layout indices per reset."""

    def __init__(self, env, *, local_ik=False):
        self.local_ik = local_ik
        if env.num_envs != 1:
            raise ValueError("Use one environment so EE and camera world origins agree")
        vision = env.obs_config["vision"]
        if vision.get("depth", False) or vision.get("approximate_depth", True):
            raise ValueError("RoboDojo must be configured for RGB-only capture")
        if not all(vision.get(k) for k in ("intrinsic_matrix", "extrinsic_matrix")):
            raise ValueError("Enable intrinsic_matrix and extrinsic_matrix")
        self.env = env
        self._guard_view = None

    def reset(self, task_name: str, seed: int = 0) -> None:
        if task_name != self.env.task_name:
            raise ValueError(f"Environment is bound to {self.env.task_name}")
        self._guard_view = None
        self.env.reset(seed=[seed])
        if self.local_ik:
            # Register the native task predicates, as EvalEnv.run_eval does.
            self.env.run_reward()
        self.__dict__.pop("_commands", None)
        self._home = (
            {a: self.joints(a).copy() for a in ARMS} if hasattr(self.env, "robot_manager") else {}
        )

    def return_home(self, arm: Literal["left", "right", "both"] = "both") -> dict:
        if arm not in (*ARMS, "both"):
            raise ValueError("Invalid arm")
        active = ARMS if arm == "both" else (arm,)
        if not getattr(self, "_home", None):
            raise RuntimeError("Reset with native arm encoders before homing")
        # Ensure grippers are open before homing (satisfies native is_all_gripper_open checks).
        for a in active:
            if not self.env.end_flag[0] and float(sum(self.fingers(a))) < 0.075:
                self.set_gripper(a, 0.088)
        start = {a: self.joints(a) for a in active}
        delta = {a: self._home[a] - start[a] for a in active}
        if not all(np.isfinite(d).all() for d in delta.values()):
            raise ValueError("Invalid joint state")
        # Simultaneous minimum-jerk profile. Maximum derivative is 1.875.
        span = max(float(np.max(abs(d))) for d in delta.values())
        n = max(1, int(np.ceil(1.875 * span / 0.04)))
        if not hasattr(self, "_commands"):
            self._commands = self._action(active[0], "arm_joint_state")
        for a in active:
            self._commands[a + "_ee_joint_state"] = np.array([1.0])
        i = 0
        for i in range(n + 5):
            if self.env.end_flag[0]:
                break
            t = min(1.0, (i + 1) / n)
            s = t**3 * (10 - 15 * t + 6 * t * t)
            for a in active:
                self._commands[a + "_arm_joint_state"] = start[a] + s * delta[a]
            self._guard_view = None
            self.env.take_action(self._commands)
            if i >= n - 1 and all(
                np.max(abs(self.joints(a) - self._home[a])) < 0.005 for a in active
            ):
                return dict(reached=True, steps=i + 1, status="home")
        return dict(
            reached=False, steps=i if self.env.end_flag[0] else i + 1, status="home_interrupted"
        )

    def snapshot(self):
        frames, flanges = self.calibration_snapshot()
        return frames, {a: flange_to_tcp(T) for a, T in flanges.items()}

    def calibration_snapshot(self):
        """Raw link6 convention for the Phase 1 calibration test only."""
        return decode_observation(self.env.get_obs())

    def get_rgb_observations(self) -> dict[str, CameraFrame]:
        frames = self.snapshot()[0]
        self._guard_view = frames["cam_head"]
        return frames

    def guard_view(self):
        if self._guard_view is None:
            return self.get_rgb_observations()["cam_head"]
        return self._guard_view

    @property
    def ended(self):
        return bool(self.env.end_flag[0])

    @property
    def action_count(self):
        return int(self.env.take_action_cnt[0])

    def get_ee_pose(self, arm: Arm) -> np.ndarray:
        if hasattr(self.env, "robot_manager"):
            pose = self.env.robot_manager.get_real_endpose(self._robot(arm), [0])[0]
            return flange_to_tcp(_pose({f"{arm}_ee_pose": pose}, arm))
        return flange_to_tcp(_pose(self.env.get_obs()["state"], arm))

    def _robot(self, arm):
        return next(r for r in self.env.robot_manager.robot_list if r.arm_name == arm + "_arm")

    def fingers(self, arm):
        return np.array(self.env.robot_manager.get_end_effector_real_val(self._robot(arm), [0])[0])

    def joints(self, arm):
        return np.array(self.env.robot_manager.get_joint(self._robot(arm), [0])[0], float)

    def command_joints(self, arm, q, *, steps=1, opening=None):
        if not hasattr(self, "_commands"):
            self._commands = self._action(arm, "arm_joint_state")
        self._commands[arm + "_arm_joint_state"] = np.array(q, float)
        if opening is not None:
            self._commands[arm + "_ee_joint_state"] = np.array([opening])
        for _ in range(steps):
            if self.ended:
                break
            self._guard_view = None
            self.env.take_action(self._commands)

    def move_joints(self, arm, goal, step=0.045, settle=4):
        q = self.joints(arm)
        n = max(1, int(np.ceil(np.max(abs(goal - q)) / step)))
        for waypoint in np.linspace(q, goal, n + 1)[1:]:
            self.command_joints(arm, waypoint)
        self.command_joints(arm, goal, steps=settle)

    def capture_multi_view(
        self, arm: Arm, look_at_3d: np.ndarray | None = None, *, target_uv=None, table_z=0.74
    ) -> list[CameraFrame]:
        if arm not in ARMS:
            raise ValueError(f"Invalid arm {arm}")
        frames = self.get_rgb_observations()
        if target_uv is not None:
            if look_at_3d is not None:
                raise ValueError("Specify one survey target")
            height, width = frames["cam_head"].rgb.shape[:2]
            if not (0 <= target_uv[0] < width and 0 <= target_uv[1] < height):
                raise ValueError("Invalid survey pixel")
            # A coarse table-plane estimate selects the survey direction only.
            # Use the elevated wrist to view the object above the jaws.
            point = ray_table_intersection(
                *target_uv, frames["cam_head"], (np.array([0, 0, 1]), -table_z)
            )
            base = np.asarray(self._robot(arm).entity_origin_pose[:3])
            delta = point - base
            yaw = np.arctan2(-delta[0], delta[1])
            goal = np.array([yaw, 0.4, 0.4, 0, 0, 0])
            moved = np.max(np.abs(self.joints(arm) - goal)) > 0.1
            self.move_joints(arm, goal)
            # Tiled RGB can lag the encoder state after a long unrendered move.
            # Flush the renderer without stepping physics.
            before = frames[f"cam_{arm}_wrist"].rgb
            self.env.obs_manager.capture_render_passes = 3
            for _ in range(5):
                frames = self.get_rgb_observations()
                after = frames[f"cam_{arm}_wrist"].rgb
                if not moved or np.mean(abs(after.astype(float) - before)) > 8:
                    break
            else:
                raise RuntimeError("Stale wrist RGB after survey")
            look_at_3d = point + [0.0, 0.0, 0.12]
        selected = []
        for name in ("cam_head", f"cam_{arm}_wrist"):
            frame = frames[name]
            if look_at_3d is not None:
                u, v, z = project_3d_to_2d(look_at_3d, frame)
                h, w = frame.rgb.shape[:2]
                if z <= 0 or not (0 <= u < w and 0 <= v < h):
                    raise ValueError(f"Target outside {name} field of view: {u, v, z}")
                if target_uv is not None:
                    roi = frame.rgb[
                        max(0, int(v) - 50) : int(v) + 51, max(0, int(u) - 50) : int(u) + 51
                    ]
                    if roi.std() < 5 or np.max(np.abs(np.diff(roi.astype(float), axis=0))) < 15:
                        raise ValueError(f"Insufficient visual detail near target in {name}")
            selected.append(frame)
        a, b = (frame.T_world_from_cam_cv[:3, 3] for frame in selected)
        if np.linalg.norm(a - b) < 0.01:
            raise ValueError("Head/wrist baseline below 1 cm")
        if look_at_3d is not None:
            x, y = look_at_3d - a, look_at_3d - b
            angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(x, y)), x @ y))
            if min(angle, 180 - angle) < (10 if target_uv is not None else 5):
                raise ValueError("Insufficient stereo angle")
        return selected

    def _action(self, arm, mode):
        if arm not in ARMS:
            raise ValueError(f"Invalid arm {arm}")
        state = self.env.get_obs()["state"]
        return {
            f"{a}_{key}": np.array(state[f"{a}_{key}"], dtype=float)
            for a in ARMS
            for key in (mode, "ee_joint_state")
        }

    def move_ee_pose(
        self,
        arm: Arm,
        T_world_from_ee: np.ndarray,
        compliant: bool = False,
        max_steps: int = 80,
        *,
        tol_pos: float | None = None,
        tol_ang: float | None = None,
    ) -> dict:
        """Bounded EvalEnv Cartesian actions. X5 exposes no force control or force readback."""
        if compliant:
            raise NotImplementedError("No compliant mode in RoboDojo take_action")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        target = checked_pose(T_world_from_ee)
        flange = tcp_to_flange(target)
        if self.local_ik:
            from ..core import kinematics as kin

            pos_thresh = 0.0018 if tol_pos is None else float(tol_pos)
            ang_thresh = 0.018 if tol_ang is None else float(tol_ang)
            q = self.joints(arm)
            # Calibrate base from measured TCP and encoders, never from scene state.
            base = tcp_to_flange(self.get_ee_pose(arm)) @ np.linalg.inv(kin.fk_local(q))
            extra = [self._home[arm]] if getattr(self, "_home", None) and arm in self._home else ()
            ik = kin.best_solution(
                arm, target, q, extra_seeds=extra, check_table=False, base_T=base
            )
            if not ik.ok:
                raise ValueError(
                    f"Unreachable X5 pose: pos_err={ik.pos_err_m:.4f}m, rot_err={ik.rot_err_deg:.2f}deg"
                )
            goal = np.asarray(ik.q, dtype=float)
            n = max(1, int(np.ceil(max(abs(q - goal)) / 0.06)))
            if n > max_steps:
                return dict(status="step_budget", reached=False, contact_force=None, steps=0)
            self.move_joints(arm, goal, step=0.06, settle=0)
            for i in range(n, min(n + 8, max_steps) + 1):
                actual = self.get_ee_pose(arm)
                dist = np.linalg.norm(target[:3, 3] - actual[:3, 3])
                angle = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()
                if dist < pos_thresh and angle < ang_thresh:
                    return dict(status="reached", reached=True, contact_force=None, steps=i)
                if i < min(n + 8, max_steps):
                    self.command_joints(arm, goal)
            return dict(
                status=f"tracking_error_{dist:.5f}m_{angle:.4f}rad",
                reached=False,
                contact_force=None,
                steps=i,
            )
        pos_thresh = 0.005 if tol_pos is None else float(tol_pos)
        ang_thresh = float(np.deg2rad(2)) if tol_ang is None else float(tol_ang)
        quat = Rotation.from_matrix(flange[:3, :3]).as_quat()
        action = self._action(arm, "ee_pose")
        action[f"{arm}_ee_pose"] = np.r_[flange[:3, 3], quat[[3, 0, 1, 2]]]
        for i in range(max_steps):
            if self.env.end_flag[0]:
                return dict(status="episode_ended", reached=False, contact_force=None, steps=i)
            self.env.take_action(action)
            actual = self.get_ee_pose(arm)
            dist = np.linalg.norm(target[:3, 3] - actual[:3, 3])
            angle = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()
            if dist <= pos_thresh and angle <= ang_thresh:
                return dict(status="reached", reached=True, contact_force=None, steps=i + 1)
        return dict(status="timeout", reached=False, contact_force=None, steps=max_steps)

    def set_gripper(self, arm: Arm, width_m: float) -> dict:
        if not 0 <= width_m <= 0.088:
            raise ValueError("X5 opening must be between 0 and 0.088 m")
        # X5 uses sign +1, [-.010, .044] per finger, mirrored travel.
        # Command zero for full closure including the configured preload.
        value = (width_m / 2 + 0.010) / 0.054 if width_m else 0.0
        if self.local_ik:
            q = (
                self._commands[arm + "_arm_joint_state"]
                if hasattr(self, "_commands")
                else self.joints(arm)
            )
            start = (np.mean(self.fingers(arm)) + 0.010) / 0.054
            for v in np.linspace(start, value, 8)[1:]:
                self.command_joints(arm, q, opening=v)
            self.command_joints(arm, q, steps=6)
            return dict(status="commanded", width_m=float(sum(self.fingers(arm))))
        action = self._action(arm, "arm_joint_state")
        action[f"{arm}_ee_joint_state"] = np.array([value])
        if self.env.end_flag[0]:
            return dict(status="episode_ended")
        self.env.take_action(action)
        measured = float(sum(self.fingers(arm))) if hasattr(self.env, "robot_manager") else width_m
        return dict(status="commanded", width_m=measured)
