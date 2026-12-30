"""Measured environment briefing generator for Dev seeds (offline harness only)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core import kinematics as kin
from ..core.robot_api import MAX_GRIPPER_WIDTH_M
from ..core.types import ARMS, Scene3D
from .evidence import plain

API_CATALOG: dict[str, list[str]] = {
    "RobotAPI": [
        "perceive(target_categories=None) -> Scene3D  # open-loop; forbidden while holding",
        "get_tcp(arm) -> np.ndarray(4, 4)",
        "get_joint_state(arm) -> {q, width_m, opening, margins, min_margin}",
        "choose_arm(target_xyz) -> 'left' | 'right'",
        "solve_ik(arm, T_tcp, allow_flip_180=False, yaw_offsets=(), check_table=True) -> IKResult",
        "move_tcp(arm, T_tcp, speed='normal', linear=True, check_table=True, allow_flip_180=False) -> dict",
        "move_waypoints(arm, poses, speed='normal', linear=True, check_table=True) -> dict",
        "wait_steps(arm, steps) -> int",
        "set_gripper(arm, open_ratio, hold_object=None) -> dict",
        "return_home(arm='both') -> dict",
        "lock_part(arm, grasp, parts=()) / part_tcp_goal(arm, part, goal_T) / part_world_pose(arm, part)",
        "check_cylinder_collision(p0, p1, obstacles, clearance=0.04) -> list[ObstacleCylinder]",
        "compute_detour_xy(p0, p1, obstacles, clearance=0.05, table_z=0.765) -> dict",
    ],
    "core.part_geometry": [
        "filter_outliers(points, k=8, sigma=2.5) -> np.ndarray",
        "fit_circle_2d_robust(xy, r_bounds=(0.008, 0.12)) -> (center_xy, radius, rms)",
        "fit_constricted_neck(obj) -> PartFrame",
        "fit_circular_rim(obj, toward_pt=None, avoid_pts=None, grasp_mode=False) -> PartFrame",
        "fit_protruding_loop(obj, part_key='handle') -> PartFrame",
        "fit_protruding_pegs(obj, min_points=12) -> list[PartFrame]",
        "build_obstacle_cylinders(scene, ignore_instance_ids=()) -> list[ObstacleCylinder]",
    ],
    "core.graph": [
        "NodeResult(status='ok'|'fail'|'retry', next_node=None, cause=None, metrics={})",
        "NodeSpec(node_id, fn, transitions={}, condition=None, max_visits=3, on_error=None)",
        "Graph(name, start, nodes, max_transitions=64, step_budget=None)",
        "GraphContext(robot, params={}, state={}, step_budget=None)",
    ],
}


def _summarize_scenes(scenes: Sequence[Scene3D]) -> dict[str, Any]:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for scene in scenes:
        for obj in scene.objects:
            pts = obj.points_xyz
            if len(pts) == 0:
                continue
            c = np.median(pts, axis=0)
            lo = np.percentile(pts, 2.0, axis=0)
            hi = np.percentile(pts, 98.0, axis=0)
            extent = hi - lo
            # Principal horizontal axis angle for coarse orientation spread.
            xy = pts[:, :2] - c[:2]
            yaw_rad = 0.0
            if len(xy) >= 6:
                _, _, vt = np.linalg.svd(xy, full_matrices=False)
                yaw_rad = float(math.atan2(vt[0, 1], vt[0, 0]))
            by_cat.setdefault(obj.category, []).append(
                {
                    "is_target": bool(obj.is_target),
                    "n_points": int(len(pts)),
                    "centroid": c,
                    "extent": extent,
                    "z_top": float(hi[2]),
                    "yaw_rad": yaw_rad,
                    "parts": sorted(obj.parts.keys()),
                }
            )

    summary: dict[str, Any] = {}
    for cat, samples in sorted(by_cat.items()):
        cents = np.vstack([s["centroid"] for s in samples])
        exts = np.vstack([s["extent"] for s in samples])
        npts = [s["n_points"] for s in samples]
        ztops = [s["z_top"] for s in samples]
        yaws = [s["yaw_rad"] for s in samples]
        yaw_span = 0.0
        for i in range(len(yaws)):
            for j in range(i + 1, len(yaws)):
                d = abs(math.atan2(math.sin(yaws[i] - yaws[j]), math.cos(yaws[i] - yaws[j])))
                yaw_span = max(yaw_span, d)
        part_keys = sorted({pk for s in samples for pk in s["parts"]})
        summary[cat] = {
            "is_target": any(s["is_target"] for s in samples),
            "observations": len(samples),
            "visible_points": [int(min(npts)), int(np.median(npts)), int(max(npts))],
            "centroid_min_m": plain(cents.min(axis=0), 4),
            "centroid_max_m": plain(cents.max(axis=0), 4),
            "centroid_span_m": plain(cents.max(axis=0) - cents.min(axis=0), 4),
            "extent_min_m": plain(exts.min(axis=0), 4),
            "extent_max_m": plain(exts.max(axis=0), 4),
            "z_top_range_m": [round(min(ztops), 4), round(max(ztops), 4)],
            "principal_yaw_span_deg": round(math.degrees(yaw_span), 1),
            "visible_parts": part_keys,
        }
    return summary


def measure_briefing(
    adapter: Any,
    provider: Any,
    task_name: str,
    dev_seeds: Sequence[int],
    target_categories: Sequence[str],
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Empirically measure robot, cameras, table, and visible objects across Dev seeds."""
    scenes: list[Scene3D] = []
    home_tcp: dict[str, list[float]] = {}
    home_q: dict[str, list[float]] = {}
    cameras_info: dict[str, dict[str, Any]] = {}
    table_zs: list[float] = []
    step_lim = int(getattr(getattr(adapter, "env", None), "step_lim", 0))

    for idx, seed in enumerate(dev_seeds):
        adapter.reset(task_name, seed=int(seed))
        scene = provider.perceive_scene(target_categories=list(target_categories))
        scenes.append(scene)
        table_zs.append(float(scene.table_z))
        if idx == 0:
            for arm in ARMS:
                tcp = adapter.get_ee_pose(arm)
                home_tcp[arm] = plain(tcp[:3, 3], 4)
                if hasattr(adapter, "joints"):
                    home_q[arm] = plain(adapter.joints(arm), 4)
            try:
                frames = adapter.get_rgb_observations()
                for cname, cam in frames.items():
                    h, w = cam.rgb.shape[:2]
                    cameras_info[cname] = {
                        "resolution": [int(w), int(h)],
                        "position_m": plain(cam.T_world_from_cam_cv[:3, 3], 4),
                        "optical_axis": plain(cam.T_world_from_cam_cv[:3, 2], 4),
                    }
            except Exception:
                pass

    table_z = float(np.median(table_zs)) if table_zs else kin.TABLE_Z
    briefing: dict[str, Any] = {
        "task": task_name,
        "split": "dev",
        "dev_seeds": [int(s) for s in dev_seeds],
        "step_limit": step_lim,
        "robot": {
            "arms": list(ARMS),
            "bases": {arm: {"xyz": list(xyz), "yaw_rad": round(yaw, 6)} for arm, (xyz, yaw) in kin.BASES.items()},
            "home_tcp_xyz": home_tcp,
            "home_joints_rad": home_q,
            "joint_limits_rad": [list(lim) for lim in kin.JOINT_LIMITS],
            "tcp_offset_m": kin.TCP_OFFSET,
            "max_gripper_width_m": MAX_GRIPPER_WIDTH_M,
        },
        "workspace": {
            "table_z_m": round(table_z, 4),
            "table_x_m": list(kin.TABLE_X),
            "table_y_m": list(kin.TABLE_Y),
            "cameras": cameras_info,
        },
        "visible_objects": _summarize_scenes(scenes),
        "api_catalog": API_CATALOG,
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "briefing.json").write_text(json.dumps(briefing, indent=2) + "\n", encoding="utf-8")
        (out_dir / "briefing.md").write_text(render_briefing_markdown(briefing), encoding="utf-8")
    return briefing


def render_briefing_markdown(briefing: dict[str, Any]) -> str:
    """Render measured briefing dict as concise Markdown for Coding Agents."""
    lines = [
        f"# Measured Environment Briefing: `{briefing['task']}`",
        "",
        f"- **Split**: `{briefing['split']}` (seeds `{briefing['dev_seeds']}`)",
        f"- **Native step limit**: `{briefing.get('step_limit')}`",
        "",
        "## 1. Robot Kinematics & Workspace",
        f"- **Table surface**: `z = {briefing['workspace']['table_z_m']} m`, "
        f"`x in {briefing['workspace']['table_x_m']}`, `y in {briefing['workspace']['table_y_m']}`",
        f"- **TCP offset**: `{briefing['robot']['tcp_offset_m']} m`, "
        f"**Max gripper opening**: `{briefing['robot']['max_gripper_width_m']} m`",
    ]
    for arm in briefing["robot"]["arms"]:
        base = briefing["robot"]["bases"][arm]
        htcp = briefing["robot"]["home_tcp_xyz"].get(arm)
        lines.append(f"- **{arm} arm**: base `{base['xyz']}` (yaw `{base['yaw_rad']} rad`), home TCP `{htcp}`")
    lines.append("- **6-joint hard limits (rad)**: `" + str(briefing["robot"]["joint_limits_rad"]) + "`")

    cams = briefing["workspace"].get("cameras") or {}
    if cams:
        lines.append("")
        lines.append("### Cameras (RGB-only)")
        for cname, info in cams.items():
            lines.append(
                f"- `{cname}`: `{info['resolution'][0]}x{info['resolution'][1]}`, "
                f"pos `{info['position_m']}`, axis `{info['optical_axis']}`"
            )

    lines.extend(["", "## 2. Visible Object Distributions (Dev Seeds)", ""])
    lines.append("| Category | Target | Obs | Vis Pts (min/med/max) | Centroid Span (m) | Extent Max (m) | z_top Range (m) | Parts |")
    lines.append("|---|---:|---:|---|---|---|---|---|")
    for cat, info in briefing.get("visible_objects", {}).items():
        lines.append(
            f"| `{cat}` | {info['is_target']} | {info['observations']} | "
            f"{info['visible_points']} | {info['centroid_span_m']} | {info['extent_max_m']} | "
            f"{info['z_top_range_m']} | {info['visible_parts']} |"
        )

    lines.extend(["", "## 3. Available Runtime APIs"])
    for mod, sigs in briefing.get("api_catalog", {}).items():
        lines.append(f"### `{mod}`")
        for sig in sigs:
            lines.append(f"- `{sig}`")
    lines.append("")
    return "\n".join(lines)
