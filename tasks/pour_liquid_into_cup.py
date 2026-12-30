"""Pure open-loop universal-primitive task script: pour liquid into cup."""

import math

from ..core.part_geometry import fit_circular_rim, fit_constricted_neck
from ..core.types import rotate, translate


def run(ex):
    scene = ex.perceive(["bottle", "cup"])
    bottle = scene.first("bottle", targets_only=True)
    cup_obj = scene.first("cup", targets_only=True)
    neck = fit_constricted_neck(bottle)
    cup = fit_circular_rim(cup_obj)
    rim = fit_circular_rim(bottle, toward_pt=cup.pos)
    ex.grip("open", neck)
    ex.align("ee", neck)
    ex.grip("close", neck)
    ex.align(rim, cup, tilt=rotate("v", math.radians(72.0)), clearance=0.020)
    ex.drive(rim, rim, rotate("v", math.radians(62.0)), speed="slow", dwell_s=2.0)
    ex.drive(rim, rim, rotate("v", -math.radians(62.0)), speed="normal")
    ex.drive(rim, cup, translate("w", 0.12), speed="normal")
    ex.drive(rim, rim, rotate("v", -math.radians(72.0)), speed="normal")
