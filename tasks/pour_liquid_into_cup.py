"""Frozen universal-primitive task script: pour liquid from bottle into cup."""

import math

import numpy as np

from ..core.types import rotate, translate


def run(ex, arm="left", *, pretilt_deg=75.0, max_deg=132.0, pour_step_deg=1.0, hold_steps=30, gap_ratio=1.15, retreat_ratio=1.15, guard=None):
    side = np.array([1.0 if arm == "left" else -1.0, 0.0, 0.0])
    neck = ex.frame("bottle", "neck", arm=arm)
    rim = ex.frame("bottle", "rim", arm=arm, task_dir_hint=side, avoid_parts=[neck])
    cup = ex.frame("cup", "opening", arm=arm)
    ex.grip("open", arm=arm, target_part=neck)
    ex.align("ee", neck, arm=arm, guard=guard)
    ex.drive("ee", neck, translate("w", -(neck.scale.h_top + ex.clear_margin_of(neck))), arm=arm, guard=guard)
    ex.grip("close", arm=arm, target_part=neck)
    hover, gap = rim.scale.H + ex.clear_margin_of(rim), gap_ratio * rim.scale.L
    ex.drive(rim, neck, translate("w", cup.T[2, 3] + hover - rim.T[2, 3]), arm=arm, guard=guard, live_ref=False)
    ex.align(rim, cup, arm=arm, guard=guard, keep_orientation=True, clearance_m=hover)
    ex.drive(rim, rim, rotate("v", -math.radians(pretilt_deg)), arm=arm, guard=guard, step_size=math.radians(3.0))
    ex.drive(rim, neck, translate("w", -(hover - max(gap, 1.5 * rim.scale.L))), arm=arm, guard=guard, live_ref=False)
    ex.drive(rim, rim, translate("u", retreat_ratio * rim.scale.L), arm=arm, guard=guard, live_ref=False)
    ex.drive(rim, neck, translate("w", -(max(gap, 1.5 * rim.scale.L) - gap)), arm=arm, guard=guard, live_ref=False)
    ex.drive(rim, rim, rotate("v", -math.radians(max_deg - pretilt_deg)), arm=arm, guard=guard, step_size=math.radians(pour_step_deg), hold_steps=hold_steps)
    ex.drive(rim, rim, rotate("v", math.radians(max_deg - pretilt_deg)), arm=arm, guard=guard, step_size=math.radians(3.0))
    ex.drive(rim, neck, translate("w", hover - gap), arm=arm, guard=guard, live_ref=False)
    ex.drive(rim, rim, rotate("v", math.radians(pretilt_deg - 28.0)), arm=arm, guard=guard, step_size=math.radians(3.0))
