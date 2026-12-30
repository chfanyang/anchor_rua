"""Minimal baseline Graph-as-Policy task: pour liquid into cup (thin RobotAPI + part_geometry)."""

from __future__ import annotations

import math

import numpy as np

from ..core.graph import ABORT, DONE, Graph, GraphContext, NodeResult, NodeSpec
from ..core.part_geometry import build_obstacle_cylinders, fit_circular_rim, fit_constricted_neck
from ..core.robot_api import canonical_grasp_tcp, local_motion
from ..core.types import rotate, translate

TASK_ID = "pour_liquid_into_cup"
TARGET_CATEGORIES = ("bottle", "cup")


def _perceive(ctx: GraphContext) -> NodeResult:
    scene = ctx.robot.perceive(list(TARGET_CATEGORIES))
    bottle = scene.first("bottle", targets_only=True)
    cup_obj = scene.first("cup", targets_only=True)
    neck = fit_constricted_neck(bottle)
    cup = fit_circular_rim(cup_obj)
    rim = fit_circular_rim(bottle, toward_pt=cup.pos)
    if not (neck.valid and cup.valid and rim.valid):
        return NodeResult("fail", cause="invalid_part_fit")
    arm = ctx.robot.choose_arm(neck.pos)
    obstacles = build_obstacle_cylinders(scene, ignore_instance_ids=(bottle.instance_id, cup_obj.instance_id))
    ctx.state.update(scene=scene, arm=arm, neck=neck, cup=cup, rim=rim, obstacles=obstacles)
    return NodeResult(
        "ok",
        metrics={"neck_w": round(neck.width, 4), "cup_d": round(cup.width, 4), "n_obs": len(obstacles)},
    )


def _grasp(ctx: GraphContext) -> NodeResult:
    arm, neck, rim = ctx.state["arm"], ctx.state["neck"], ctx.state["rim"]
    open_ratio = min(1.0, (neck.width + 0.024) / 0.088)
    ctx.robot.set_gripper(arm, open_ratio, hold_object=False)
    grasp_tcp = canonical_grasp_tcp(neck)
    pre_tcp = grasp_tcp.copy()
    pre_tcp[:3, 3] = grasp_tcp[:3, 3] + neck.T[:3, 2] * 0.08
    res = ctx.robot.move_waypoints(arm, [pre_tcp, grasp_tcp], speed="normal", linear=True)
    if not res["ok"]:
        return NodeResult("fail", cause=res.get("error") or "grasp_approach_failed")
    g = ctx.robot.set_gripper(arm, 0.0)
    if not g["holding"]:
        return NodeResult("fail", cause="empty_grasp", metrics={"width_m": g["width_m"]})
    ctx.robot.lock_part(arm, neck, [rim])
    return NodeResult("ok", metrics={"grip_width_m": g["width_m"], "steps": res["steps"]})


def _transport(ctx: GraphContext) -> NodeResult:
    arm, rim, cup = ctx.state["arm"], ctx.state["rim"], ctx.state["cup"]
    pre_tilt_deg = float(ctx.params.get("pre_tilt_deg", 70.0))
    clearance_m = float(ctx.params.get("clearance_m", 0.025))
    rim_dst = rim.T.copy()
    rim_dst[:3, 3] = cup.pos + np.array([0.0, 0.0, clearance_m], dtype=np.float64)
    rim_tilted = local_motion(rim_dst, rim_dst, rotate("v", math.radians(pre_tilt_deg)))
    goal_tcp = ctx.robot.part_tcp_goal(arm, rim, rim_tilted)
    cur_tcp = ctx.robot.get_tcp(arm)
    plan = ctx.robot.compute_detour_xy(cur_tcp[:3, 3], goal_tcp[:3, 3], ctx.state["obstacles"], table_z=ctx.robot.table_z)
    z_c = max(plan["z_cruise"], float(goal_tcp[2, 3]) + 0.03)
    waypoints = []
    lift = cur_tcp.copy()
    lift[2, 3] = max(float(cur_tcp[2, 3]) + 0.05, z_c)
    waypoints.append(lift)
    for dxy in plan["detour_xy"]:
        mid = goal_tcp.copy()
        mid[:2, 3], mid[2, 3] = dxy, z_c
        waypoints.append(mid)
    above = goal_tcp.copy()
    above[2, 3] = max(float(goal_tcp[2, 3]) + 0.03, z_c)
    waypoints.extend([above, goal_tcp])
    res = ctx.robot.move_waypoints(arm, waypoints, speed="normal", linear=True)
    ctx.state["pre_tilt_deg"] = pre_tilt_deg
    if not res["ok"]:
        return NodeResult("fail", cause=res.get("error") or "transport_failed")
    return NodeResult("ok", metrics={"steps": res["steps"], "z_cruise": round(z_c, 4)})


def _pour(ctx: GraphContext) -> NodeResult:
    arm, rim = ctx.state["arm"], ctx.state["rim"]
    pour_deg = float(ctx.params.get("pour_deg", 60.0))
    dwell_steps = int(ctx.params.get("dwell_steps", 28))
    start_rim = ctx.robot.part_world_pose(arm, rim)
    poses = [
        ctx.robot.part_tcp_goal(arm, rim, local_motion(start_rim, start_rim, rotate("v", math.radians(pour_deg)), f))
        for f in (0.25, 0.5, 0.75, 1.0)
    ]
    res = ctx.robot.move_waypoints(arm, poses, speed="slow", linear=True)
    if not res["ok"]:
        return NodeResult("fail", cause=res.get("error") or "pour_tilt_failed")
    waited = ctx.robot.wait_steps(arm, dwell_steps)
    ctx.state["pour_deg"] = pour_deg
    return NodeResult("ok", metrics={"steps": res["steps"] + waited, "pour_deg": pour_deg})


def _recover(ctx: GraphContext) -> NodeResult:
    arm, rim, cup = ctx.state["arm"], ctx.state["rim"], ctx.state["cup"]
    pour_deg = float(ctx.state.get("pour_deg", 60.0))
    pre_tilt_deg = float(ctx.state.get("pre_tilt_deg", 70.0))
    cur_rim = ctx.robot.part_world_pose(arm, rim)
    back1 = local_motion(cur_rim, cur_rim, rotate("v", -math.radians(pour_deg)))
    lifted = local_motion(back1, cup.T, translate("w", 0.10))
    upright = local_motion(lifted, lifted, rotate("v", -math.radians(pre_tilt_deg)))
    poses = [ctx.robot.part_tcp_goal(arm, rim, p) for p in (back1, lifted, upright)]
    res = ctx.robot.move_waypoints(arm, poses, speed="normal", linear=True)
    if not res["ok"]:
        return NodeResult("fail", cause=res.get("error") or "recover_failed")
    return NodeResult("ok", metrics={"steps": res["steps"]})


def build_graph(params: dict | None = None) -> Graph:
    del params
    return Graph(
        name=TASK_ID,
        start="perceive",
        max_transitions=16,
        nodes={
            "perceive": NodeSpec("perceive", _perceive, {"ok": "grasp", "fail": ABORT}, max_visits=2, on_error=ABORT),
            "grasp": NodeSpec("grasp", _grasp, {"ok": "transport", "fail": ABORT}, max_visits=2, on_error=ABORT),
            "transport": NodeSpec("transport", _transport, {"ok": "pour", "fail": ABORT}, max_visits=2, on_error=ABORT),
            "pour": NodeSpec("pour", _pour, {"ok": "recover", "fail": "recover"}, max_visits=2, on_error="recover"),
            "recover": NodeSpec("recover", _recover, {"ok": DONE, "fail": ABORT}, max_visits=2, on_error=ABORT),
        },
    )
