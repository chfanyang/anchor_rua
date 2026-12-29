"""Independent RGB checks for routes and obstacle-aware contour ranking."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.part_memory import MaskPCA, contour_choice, route
from ..services.vision_client import VisionClient


def probe(client, out):
    out.mkdir(exist_ok=True, parents=True)
    report = {"input": "synthetic uniform disks, real visual backend", "disks": []}
    canonical = None
    for n in [110, 200, 320]:
        rgb = np.full((400, 500, 3), 112, np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        center = np.array([250, 200])
        cv2.circle(mask, tuple(center), n // 2, 1, -1)
        mask = mask.astype(bool)
        rgb[mask] = 235
        q = client.dino_features(rgb, mask, [center])
        hit = client.dino_match(rgb, mask, q)
        decision = route(hit["peak_score"], hit["spatial_spread_px"])
        basis = MaskPCA(mask)
        if canonical is None:
            canonical = basis.canonical(center)
        point = basis.restore(canonical) if decision == "B" else hit["uv"]
        report["disks"].append(
            dict(
                diameter=n,
                peak=hit["peak_score"],
                spread_px=hit["spatial_spread_px"],
                route=decision,
                point=np.asarray(point).tolist(),
            )
        )
        cv2.imwrite(str(out / f"disk_{n}.png"), rgb)
        cv2.imwrite(
            str(out / f"heat_{n}.png"),
            cv2.applyColorMap(np.uint8(np.clip(hit["heatmap"], 0, 1) * 255), cv2.COLORMAP_TURBO),
        )
    # A gripper blocks the task-facing part of the contour.
    angle = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    pts = center + (n / 2 - 2) * np.c_[np.cos(angle), np.sin(angle)]
    obstacle = np.zeros_like(mask)
    obstacle[165:245, 380:480] = True
    display = rgb.copy()
    display[obstacle] = (40, 80, 220)

    def reach(p):
        return np.clip(p[:, 1] / 400, 0, 1)

    for key, avoid, color in [("free", [], (0, 180, 255)), ("blocked", [obstacle], (0, 150, 10))]:
        i, _ = contour_choice(pts, center, np.array([1, 0]), avoid, reach)
        x, y = pts[i].round().astype(int)
        report[key] = [int(x), int(y)]
        cv2.drawMarker(display, (x, y), color, cv2.MARKER_CROSS, 22, 3)
    cv2.imwrite(str(out / "contour.png"), display)
    assert (
        report["free"] != report["blocked"]
        and obstacle[tuple(report["free"][::-1])]
        and not obstacle[y, x]
    )
    (out / "probe.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(probe(VisionClient(args.socket), args.out))
