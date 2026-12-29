"""Per-episode semantic edits. No generated Python and no numerical pose interface."""

import json
import re
from dataclasses import replace

import numpy as np

SCHEMA = {
    "grasp_part": ["neck", "body", "handle", "rim"],
    "avoid_objs": "list of at most 8 object names",
    "local_offset_xyz": "three dimensionless fractions of local L,W,H in [-0.25,0.25]",
    "approach_clearance_delta_m": "metres added to high approach only, 0 to 0.04",
    "pour_step_deg": "degrees per tilt waypoint, 0.75 to 1.3, nominal 1",
    "hold_steps": "integer 12 to 60",
}
LIMITS = {
    "hold_steps": (12, 60),
    "pour_step_deg": (0.75, 1.3),
    "approach_clearance_delta_m": (0, 0.04),
}


def numeric(x, lo, hi):
    return type(x) in (float, int) and lo <= x <= hi


def validate_patch(patch):
    if type(patch) != dict or not patch or patch.keys() - SCHEMA.keys():
        raise ValueError("Only semantic slots and local scalars allowed")
    for k, v in patch.items():
        if k in LIMITS:
            ok = numeric(v, *LIMITS[k]) and (k != "hold_steps" or type(v) is int)
        elif k == "grasp_part":
            ok = type(v) == str and v in SCHEMA[k]
        elif k == "avoid_objs":
            ok = (
                type(v) == list
                and len(v) <= 8
                and all(type(s) == str and re.fullmatch("[a-z][a-z0-9_]{0,39}", s) for s in v)
            )
        else:
            ok = type(v) == list and len(v) == 3 and all(numeric(x, -0.25, 0.25) for x in v)
        if not ok:
            raise ValueError(f"Invalid {k}")
    return patch


def apply_patch(ex, arm, grasp, settings, patch):
    """Validate the whole transaction before publishing a new grasp or exclusion list."""
    validate_patch(patch)
    target = grasp
    if "grasp_part" in patch:
        if ex.chain.held(arm):
            raise ValueError("Cannot switch grips while carrying an object")
        target = ex.frame(grasp.obj, patch["grasp_part"], arm)
        if target.scale.W > ex.max_width:
            raise ValueError("INFEASIBLE_WIDTH")
    avoid = tuple(patch.get("avoid_objs", ex.avoid))
    if any(name not in ex.obstacles for name in avoid):
        raise ValueError("Unobserved obstacle")
    changes = {k: v for k, v in patch.items() if k in LIMITS}
    if "local_offset_xyz" in patch:
        changes["local_offset_xyz"] = tuple(patch["local_offset_xyz"])
    updated = replace(settings, **changes)
    ex.avoid = avoid
    return target, updated


class RuntimePatcher:
    def __init__(self, model, script, events):
        if len(script.splitlines()) > 20:
            raise ValueError("Semantic script too long")
        self.model, self.script, self.events = model, script, events

    def handle(self, event, stage, state):
        row = dict(stage=stage, event_type=event.event_type, error_px=event.error_px)
        self.events.append(row)
        if event.event_type == "DRIFT_DETECTED":
            # Stop sending commands. Only the moved object's frame is replaced.
            old = state.receiver
            new = state.refresh(event.observed)
            state.receiver = new
            row.update(
                vlm_calls=0, shift_mm=float(np.linalg.norm(new.T[:3, 3] - old.T[:3, 3]) * 1000)
            )
            return
        if event.event_type != "USER_OVERRIDE":
            raise event
        # Keep the read-only program outside the JSON object to avoid echoing
        # the entire input envelope. End with the output schema instruction.
        prompt = (
            f"Task stage: {stage}. Read-only Python for context only:\n"
            + self.script
            + "\nThe only writable parameter names and constraints are:\n"
            + json.dumps(SCHEMA)
            + "\nOperator instruction: "
            + event.user_text
            + "\nOutput ONLY a flat JSON patch with changed parameter names as keys and their new values. "
            "Convert mm to metres. No script, markdown, poses, coordinates or extra fields."
        )
        row.update(user_text=event.user_text, vlm_calls=1)
        try:
            patch = self.model.semantic(prompt)
        finally:
            row["response"] = getattr(self.model, "last", {})
        row["patch"] = validate_patch(patch)
        state.grasp, state.settings = apply_patch(
            state.ex, state.arm, state.grasp, state.settings, patch
        )
