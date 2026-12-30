"""Minimal baseline Graph-as-Policy task: hang mugs on rack (thin RobotAPI + part_geometry)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.graph import ABORT, DONE, Graph, GraphContext, NodeResult, NodeSpec
from ..core.part_geometry import (
    build_obstacle_cylinders,
    fit_circular_rim,
    fit_protruding_loop,
    fit_protruding_pegs,
)
from ..core.robot_api import canonical_grasp_tcp, local_motion
from ..core.types import translate

TASK_ID = "hang_mugs"
TARGET_CATEGORIES = ("mug", "mug_rack")


def _perceive(ctx: GraphContext) -> NodeResult:
    scene = ctx.robot.perceive(list(TARGET_CATEGORIES))
    rack = scene.first("mug_rack", targets_only=True)
    pegs = fit_protruding_pegs(rack)
    mugs = sorted(scene.by_category("mug", targets_only=True), key=lambda o: float(o.points_xyz[:, 0].mean()))
    if not pegs or not mugs:
        return NodeResult("fail", cause="missing_targets", metrics={"n_mugs": len(mugs), "n_pegs": len(pegs)})
    ctx.state.update(scene=scene, rack=rack, pegs=pegs, mugs=mugs, idx=0, hung_attempts=0)
    return NodeResult("ok", metrics={"n_mugs": len(mugs), "n_pegs": len(pegs)})


def _select_item(ctx: GraphContext) -> NodeResult:
    mugs, pegs, idx = ctx.state["mugs"], ctx.state["pegs"], int(ctx.state["idx"])
    while idx < min(len(mugs), len(pegs)):
        mug, peg = mugs[idx], pegs[idx]
        handle = fit_protruding_loop(mug, "handle")
        if handle.valid:
            grasp = fit_circular_rim(mug, avoid_pts=handle.pos, grasp_mode=True)
            if grasp.valid:
                arm = ctx.robot.choose_arm(grasp.pos)
                obs = build_obstacle_cylinders(
                    ctx.state["scene"], ignore_instance_ids=(mug.instance_id, ctx.state["rack"].instance_id)
                )
                ctx.state.update(idx=idx, mug=mug, peg=peg, handle=handle, grasp=grasp, arm=arm, obstacles=obs)
                return NodeResult("ok", next_node="grasp_item", metrics={"item_idx": idx})
        idx += 1
    ctx.state["idx"] = idx
    return NodeResult("ok", next_node="return_home", metrics={"completed_items": ctx.state["hung_attempts"]})


def _grasp_item(ctx: GraphContext) -> NodeResult:
    arm, grasp, handle = ctx.state["arm"], ctx.state["grasp"], ctx.state["handle"]
    ctx.robot.set_gripper(arm, min(1.0, (grasp.width + 0.025) / 0.088), hold_object=False)
    grasp_tcp = canonical_grasp_tcp(grasp)
    pre_tcp = grasp_tcp.copy()
    pre_tcp[:3, 3] = grasp_tcp[:3, 3] + grasp.T[:3, 2] * 0.075
    res = ctx.robot.move_waypoints(arm, [pre_tcp, grasp_tcp], speed="normal", linear=True)
    if not res["ok"]:
        ctx.state["idx"] += 1
        return NodeResult("fail", next_node="select_item", cause=res.get("error") or "grasp_approach_failed")
    g = ctx.robot.set_gripper(arm, 0.0)
    if not g["holding"]:
        ctx.robot.set_gripper(arm, 1.0, hold_object=False)
        ctx.state["idx"] += 1
        return NodeResult("fail", next_node="select_item", cause="empty_grasp")
    ctx.robot.lock_part(arm, grasp, [handle])
    return NodeResult("ok", metrics={"grip_width_m": g["width_m"], "steps": res["steps"]})


def _best_loop_goal(cur_handle_T: np.ndarray, peg_T: np.ndarray, standoff_m: float) -> np.ndarray:
    """Choose between the two flip_180 aperture faces keeping +u upward."""
    cand_a = peg_T.copy()
    cand_b = peg_T.copy()
    cand_b[:3, :3] = peg_T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    ang = lambda T: float(Rotation.from_matrix(cur_handle_T[:3, :3].T @ T[:3, :3]).magnitude())
    chosen = cand_a if ang(cand_a) <= ang(cand_b) else cand_b
    chosen[:3, 3] = peg_T[:3, 3] + peg_T[:3, 2] * standoff_m
    return chosen


def _place_on_peg(ctx: GraphContext) -> NodeResult:
    arm, handle, peg = ctx.state["arm"], ctx.state["handle"], ctx.state["peg"]
    standoff_m = float(ctx.params.get("standoff_m", 0.055))
    insert_m = float(ctx.params.get("insert_m", 0.060))
    cur_handle = ctx.robot.part_world_pose(arm, handle)
    standoff_h = _best_loop_goal(cur_handle, peg.T, standoff_m)
    standoff_tcp = ctx.robot.part_tcp_goal(arm, handle, standoff_h)
    cur_tcp = ctx.robot.get_tcp(arm)
    plan = ctx.robot.compute_detour_xy(cur_tcp[:3, 3], standoff_tcp[:3, 3], ctx.state["obstacles"], table_z=ctx.robot.table_z)
    z_c = max(plan["z_cruise"], float(cur_tcp[2, 3]) + 0.06, float(standoff_tcp[2, 3]))
    lift = cur_tcp.copy()
    lift[2, 3] = z_c
    waypoints = [lift]
    for dxy in plan["detour_xy"]:
        mid = standoff_tcp.copy()
        mid[:2, 3], mid[2, 3] = dxy, z_c
        waypoints.append(mid)
    waypoints.append(standoff_tcp)
    res = ctx.robot.move_waypoints(arm, waypoints, speed="normal", linear=True)
    if not res["ok"]:
        ctx.robot.set_gripper(arm, 1.0, hold_object=False)
        ctx.state["idx"] += 1
        return NodeResult("fail", next_node="select_item", cause=res.get("error") or "peg_align_failed")

    seated_h = local_motion(standoff_h, peg.T, translate("w", -insert_m))
    seat_tcp = ctx.robot.part_tcp_goal(arm, handle, seated_h)
    res_in = ctx.robot.move_tcp(arm, seat_tcp, speed="slow", linear=True)
    ctx.robot.wait_steps(arm, 4)
    ctx.robot.set_gripper(arm, 1.0, hold_object=False)
    retreat_tcp = local_motion(ctx.robot.get_tcp(arm), peg.T, translate("u", -0.045))
    ctx.robot.move_tcp(arm, retreat_tcp, speed="normal", linear=True)
    ctx.state["idx"] += 1
    ctx.state["hung_attempts"] += 1
    if not res_in["ok"]:
        return NodeResult("fail", next_node="select_item", cause=res_in.get("error") or "peg_insert_failed")
    return NodeResult("ok", metrics={"steps": res["steps"] + res_in["steps"], "item_idx": ctx.state["idx"] - 1})


def _return_home(ctx: GraphContext) -> NodeResult:
    res = ctx.robot.return_home("both")
    return NodeResult("ok" if res.get("reached", True) else "fail", metrics={"steps": int(res.get("steps", 0))})


def build_graph(params: dict | None = None) -> Graph:
    del params
    return Graph(
        name=TASK_ID,
        start="perceive",
        max_transitions=32,
        nodes={
            "perceive": NodeSpec("perceive", _perceive, {"ok": "select_item", "fail": ABORT}, max_visits=2, on_error=ABORT),
            "select_item": NodeSpec("select_item", _select_item, {"ok": "grasp_item", "fail": "return_home"}, max_visits=8, on_error="return_home"),
            "grasp_item": NodeSpec("grasp_item", _grasp_item, {"ok": "place_on_peg", "fail": "select_item"}, max_visits=6, on_error="select_item"),
            "place_on_peg": NodeSpec("place_on_peg", _place_on_peg, {"ok": "select_item", "fail": "select_item"}, max_visits=6, on_error="select_item"),
            "return_home": NodeSpec("return_home", _return_home, {"ok": DONE, "fail": DONE}, max_visits=2, on_error=DONE),
        },
    )
