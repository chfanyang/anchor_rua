"""Frozen semantics. Motion slots refer to the calibrated local parameters in pour_motion."""


def pour(p):
    p.frame("bottle", "neck")
    p.frame("bottle", "rim")
    p.frame("cup", "rim")
    p.grip("open")
    p.align("ee", "grasp")
    p.drive("ee", "grasp", "descend")
    p.grip("close")
    p.drive("rim", "rim", "lift")
    p.align("rim", "receiver")
    p.drive("rim", "rim", "dry_tilt")
    p.drive("rim", "rim", "pretilt")
    p.drive("rim", "level", "lower")
    p.drive("rim", "level", "backoff")
    p.drive("rim", "level", "gap")
    p.drive("rim", "rim", "pour")
    p.drive("rim", "rim", "hold")
    p.drive("rim", "rim", "reverse")
    p.drive("rim", "level", "raise")
    p.drive("rim", "rim", "return")
