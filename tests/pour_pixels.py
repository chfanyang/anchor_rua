"""Hand labels at 640x480, pour_liquid_into_cup, seed directory 0, layout 0.
Each pair is ordered (head, right wrist) after aiming at survey pixel (275,230).
"""

from ..core.primitives import ManualPart

MOUTH = ((245, 218), (186.5, 162))
NECK = ((252, 236), (197, 225))
LIP = ((256, 218), (197, 167))
FAR_LIP = ((234, 218), (176, 157))
RECEIVER = ((305, 185.5), (400.5, 271.5))
EDGE = ((320, 186), (428, 285))
FOOT = ((271, 283), (226, 392))

MARKS = {
    ("cup", "neck"): ManualPart(NECK, MOUTH, ((242, 236), (262, 236)), MOUTH, (0.0, 1.0, 0.0)),
    ("cup", "rim"): ManualPart(LIP, FAR_LIP, ((234, 218), (256, 218)), MOUTH),
    ("bowl", "center"): ManualPart(RECEIVER, EDGE, ((290, 186), (320, 186)), RECEIVER),
}
