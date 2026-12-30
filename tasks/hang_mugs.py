"""Pure open-loop universal-primitive task script: hang mugs on rack."""

from ..core.part_geometry import fit_circular_rim, fit_protruding_loop, fit_protruding_pegs
from ..core.types import translate


def run(ex):
    scene = ex.perceive(["mug", "mug_rack"])
    rack = scene.first("mug_rack", targets_only=True)
    pegs = fit_protruding_pegs(rack)
    mugs = sorted(scene.by_category("mug", targets_only=True), key=lambda o: float(o.points_xyz[:, 0].mean()))
    for mug, peg in zip(mugs, pegs):
        handle = fit_protruding_loop(mug, "handle")
        if not handle.valid:
            continue
        grasp = fit_circular_rim(mug, avoid_pts=handle.pos, grasp_mode=True)
        ex.grip("open", grasp)
        if not ex.align("ee", grasp).ok:
            continue
        if not ex.grip("close", grasp).ok:
            continue
        if not ex.align(handle, peg, clearance=0.055, approach_axis="w", approach_dist=0.035).ok:
            continue
        ex.drive(handle, peg, translate("w", -0.062), speed="slow", dwell_s=0.2)
        ex.grip("open")
        ex.drive("ee", peg, translate("u", -0.045), speed="normal")
    ex.return_home()
