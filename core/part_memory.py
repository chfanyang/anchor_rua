"""Local geometry priors and a bounded bank of per-anchor descriptors."""

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Archetype:
    name: str
    symmetry_type: str = "point"
    needs_roll: bool = False
    residual_alpha_u: float = 0.0
    residual_vw_rpy: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)
    clear_margin_m: float = 0.04
    width_margin_m: float = 0.015
    T_part_from_tcp_template: list = field(default_factory=lambda: np.eye(4).tolist())
    articulation_axis: tuple | None = None

    def metric_offset(self, scale):
        dv, dw, *rpy = self.residual_vw_rpy
        return np.array([self.residual_alpha_u * scale.L, dv * scale.W, dw * scale.H]), tuple(rpy)


@dataclass
class AnchorVisualSpec:
    dino_feats: np.ndarray
    canonical_2d: tuple[float, float]


@dataclass
class PartMemoryEntry:
    part_key: str
    archetype: Archetype
    anchors: list[AnchorVisualSpec]
    success_count: int = 0
    fail_count: int = 0


def route(peak, spread, *, peak_background=None, texture=None, inconsistent=False):
    if peak is None or not np.isfinite(peak) or peak < 0.55:
        return "C"
    flat = peak_background is not None and peak_background < 1.08
    diffuse = peak_background is not None and spread > 5 and peak_background < 1.18
    uniform = texture is not None and texture < 22
    return "B" if inconsistent or flat or diffuse or uniform or spread > 18.0 else "A"


def route_metrics(result, rgb, mask, domain=None, *, inconsistent=False):
    """Peak/background excludes the local peak. Erosion suppresses border contrast."""
    search = mask if domain is None else mask & domain
    y, x = np.where(search)
    if not len(x):
        raise ValueError("Empty routing mask")
    scores = result["heatmap"][y, x]
    px, py = result["uv"]
    outside = (x - px) ** 2 + (y - py) ** 2 > max(4.0, len(x) * 0.015)
    background = float(np.median(scores[outside] if outside.any() else scores))
    ratio = max(result["peak_score"], 0.0) / max(0.001, background)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    values = rgb[interior if interior.any() else mask].astype(float)
    texture = float(
        np.linalg.norm(np.percentile(values, 90, axis=0) - np.percentile(values, 10, axis=0))
    )
    stats = dict(peak_background=ratio, texture=texture, inconsistent=inconsistent)
    return route(result["peak_score"], result["spatial_spread_px"], **stats), stats


def pixels(mask):
    return np.argwhere(mask)[:, ::-1].astype(float)


class MaskPCA:
    """Sign-stable silhouette basis, normalized independently on both axes."""

    def __init__(self, mask):
        self.xy = pixels(mask)
        if len(self.xy) < 5:
            raise ValueError("Empty part mask")
        self.mean = self.xy.mean(0)
        _, _, axes = np.linalg.svd(self.xy - self.mean, full_matrices=False)
        major = axes[0]
        if major[np.argmax(abs(major))] < 0:
            major = -major
        self.axes = np.array([major, [-major[1], major[0]]])
        proj = (self.xy - self.mean) @ self.axes.T
        self.mid = (proj.max(0) + proj.min(0)) / 2
        self.span = np.maximum(np.ptp(proj, axis=0) / 2, 0.5)

    def canonical(self, uv):
        return tuple(np.clip(((uv - self.mean) @ self.axes.T - self.mid) / self.span, -1, 1))

    def restore(self, coord):
        p = self.mean + (self.mid + self.span * np.asarray(coord)) @ self.axes
        return self.xy[np.argmin(np.linalg.norm(self.xy - p, axis=1))]


def contour_choice(
    coords, center, task_direction, obstacles=(), reachability=None, weights=(0.5, 0.35, 0.15)
):
    """Rank visible candidates by task direction, obstacle clearance and reach."""
    candidates = np.asarray(coords, float)
    if not len(candidates):
        raise ValueError("No feasible contour points")
    v = candidates - center
    alignment = (v @ task_direction) / np.maximum(
        np.linalg.norm(v, axis=1) * np.linalg.norm(task_direction), 1e-8
    )
    clearance = np.ones(len(candidates))
    for obstacle in obstacles:
        dist = cv2.distanceTransform((~np.asarray(obstacle, bool)).astype("uint8"), cv2.DIST_L2, 5)
        x, y = np.rint(candidates).astype(int).T
        clearance = np.minimum(clearance, dist[y, x] / max(2.0, float(np.linalg.norm(v, axis=1).mean())))
    reach = np.ones(len(candidates)) if reachability is None else np.asarray(reachability(candidates))
    scores = np.array(weights) @ np.stack([(alignment + 1) / 2, clearance, reach])
    scores[(reach <= 0) | (clearance <= 0)] = -np.inf
    if not np.isfinite(scores).any():
        raise ValueError("No clear reachable contour")
    return int(scores.argmax()), scores


class PartMemory:
    """One atomic index references immutable .npy files. No model receives the index."""

    def __init__(self, root, archetypes=(), capacity=16):
        self.root = Path(root)
        self.index = self.root / "index.json"
        self.capacity = capacity
        self.entries = {}
        self.priors = {a.name: a for a in archetypes}
        if self.index.exists():
            state = json.loads(self.index.read_text())
            if state["version"] != 1:
                raise ValueError("Unsupported memory schema")
            for name, data in state["archetypes"].items():
                allowed = {f.name for f in Archetype.__dataclass_fields__.values()}
                clean = {k: v for k, v in data.items() if k in allowed}
                if "residual_vw_rpy" in clean:
                    clean["residual_vw_rpy"] = tuple(clean["residual_vw_rpy"])
                self.priors[name] = Archetype(**clean)
            for key, row in state["parts"].items():
                anchors = []
                for item in row["anchors"]:
                    if not re.fullmatch(r"[0-9a-f]{32}\.npy", item["file"]):
                        raise ValueError("Bad bank path")
                    bank = np.load(self.root / item["file"], allow_pickle=False)
                    anchors.append(AnchorVisualSpec(bank, tuple(item["canonical"])))
                self.entries[key] = PartMemoryEntry(
                    key, self.priors[row["archetype"]], anchors, row["success_count"], row["fail_count"]
                )

    def lookup(self, key, archetype):
        entry = self.entries.get(key)
        if entry and entry.archetype.name != archetype:
            raise ValueError("Mismatched archetype")
        return entry, self.priors[archetype]

    def commit(self, pending, *, task_success):
        if not task_success:
            return False
        self.root.mkdir(parents=True, exist_ok=True)
        updated = self.entries.copy()
        for entry in pending:
            old = updated.get(entry.part_key)
            if old:
                for a, b in zip(old.anchors, entry.anchors, strict=True):
                    b.dino_feats = np.vstack((a.dino_feats, b.dino_feats))[-self.capacity :]
            updated[entry.part_key] = PartMemoryEntry(
                entry.part_key,
                entry.archetype,
                entry.anchors,
                (old.success_count if old else 0) + 1,
                old.fail_count if old else 0,
            )
        state = dict(version=1, archetypes={k: asdict(v) for k, v in self.priors.items()}, parts={})
        oldfiles = []
        if self.index.exists():
            oldfiles = [
                a["file"]
                for e in json.loads(self.index.read_text())["parts"].values()
                for a in e["anchors"]
            ]
        for key, e in updated.items():
            records = []
            for anchor in e.anchors:
                name = uuid.uuid4().hex + ".npy"
                np.save(
                    self.root / name,
                    np.asarray(anchor.dino_feats[-self.capacity :], np.float32),
                    allow_pickle=False,
                )
                records.append(dict(file=name, canonical=anchor.canonical_2d))
            state["parts"][key] = dict(
                archetype=e.archetype.name,
                anchors=records,
                success_count=e.success_count,
                fail_count=e.fail_count,
            )
        tmp = self.root / (uuid.uuid4().hex + ".json")
        tmp.write_text(json.dumps(state, indent=2, allow_nan=False))
        tmp.replace(self.index)
        self.entries = updated
        for f in oldfiles:
            if re.fullmatch(r"[0-9a-f]{32}\.npy", f):
                (self.root / f).unlink(missing_ok=True)
        return True
