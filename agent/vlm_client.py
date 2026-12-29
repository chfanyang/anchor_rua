"""Discrete Set-of-Mark cold start. Only a main-view crop and a prompt leave this module."""

import json
import os
import re
import time
import urllib.request

import cv2
import numpy as np

from ..services.vision_client import png


def render_som(rgb, mask, points):
    pts = np.rint(points).astype(int)
    if not 8 <= len(pts) <= 12 or len(set(map(tuple, pts))) != len(pts):
        raise ValueError("Supply 8 to 12 distinct dots")
    h, w = mask.shape
    for x, y in pts:
        if not (0 <= x < w and 0 <= y < h and mask[y, x]):
            raise ValueError("Dot outside object")
    # Enlarge the relevant region. Marginal callouts keep the dots legible on thin parts.
    lo = np.maximum(pts.min(0) - 10, 0)
    hi = np.minimum(pts.max(0) + 11, [w, h])
    scale = 500 / max(hi - lo)
    crop = rgb[lo[1] : hi[1], lo[0] : hi[0]].copy()
    crop[~mask[lo[1] : hi[1], lo[0] : hi[0]]] //= 3
    enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    out = np.full((600, 680, 3), 32, np.uint8)
    offset = (np.asarray([680, 600]) - enlarged.shape[:2][::-1]) // 2
    u, v = offset
    out[v : v + enlarged.shape[0], u : u + enlarged.shape[1]] = enlarged
    dots = np.rint((pts - lo + 0.5) * scale + offset - 0.5).astype(int)
    for group in np.array_split(np.argsort(dots[:, 0]), 2):
        for i, j in enumerate(group[np.argsort(dots[group, 1])]):
            x = 40 if j in np.argsort(dots[:, 0])[: (len(dots) + 1) // 2] else 640
            y = round(600 * (i + 1) / (len(group) + 1))
            p = tuple(dots[j])
            cv2.line(out, (x, y), p, (250, 210, 40), 1, cv2.LINE_AA)
            cv2.circle(out, (x, y), 20, (250, 210, 40), -1)
            cv2.putText(
                out,
                str(j + 1),
                (x - 9 * len(str(j + 1)), y + 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.83,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
    for dot in dots:
        cv2.circle(out, tuple(dot), 5, (0, 0, 0), -1)
        cv2.circle(out, tuple(dot), 3, (255, 230, 0), -1)
    return out


class VLMClient:
    def __init__(
        self, mode="openai", *, vision=None, base_url=None, api_key=None, model=None, mock=None
    ):
        self.mode = mode
        self.vision = vision
        self.mock = mock
        self.base_url = (
            base_url
            or os.getenv("VLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("VLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("VLM_MODEL")
        self.calls = {"real": 0, "mock": 0}
        if mode not in ("openai", "local", "mock", "disabled"):
            raise ValueError(mode)

    def semantic(self, prompt, *, rgb=None, choices=None):
        """One local request only, including on transport or validation failure."""
        if self.mode != "local":
            raise ValueError("Semantic inference requires the local model")
        fields = dict(prompt=prompt)
        if rgb is not None:
            fields["rgb"] = png(rgb)
        if choices:
            fields["choices"] = [json.dumps(c, separators=(",", ":")) for c in choices]
        self.calls["real"] += 1
        start = time.monotonic()
        self.last = self.vision.request("/semantic", **fields)
        self.last["wall_s"] = time.monotonic() - start
        return strict_json(self.last["text"])

    def _query(self, img, prompt, groups):
        if self.mode == "disabled":
            raise RuntimeError("Cold start forbidden on held-out seed")
        if self.mode == "mock":
            self.calls["mock"] += 1
            return json.dumps(
                self.mock(img, prompt, groups) if self.mock else [g[len(g) // 2] for g in groups]
            )
        self.calls["real"] += 1
        if self.mode == "local":
            return self.vision.request("/som", rgb=png(img), prompt=prompt)["text"]
        if not self.api_key or not self.model:
            raise ValueError("Configure VLM_MODEL and VLM_API_KEY")
        body = dict(
            model=self.model,
            messages=[
                dict(
                    role="user",
                    content=[
                        dict(type="text", text=prompt),
                        dict(
                            type="image_url",
                            image_url=dict(url="data:image/png;base64," + png(img)),
                        ),
                    ],
                )
            ],
            temperature=0,
            max_tokens=72,
        )
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key},
        )
        with urllib.request.urlopen(req, timeout=90) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    def select_som_anchors(
        self,
        rgb,
        mask,
        points,
        groups=None,
        description="",
        *,
        num_anchors=None,
        view_index=0,
        out=None,
    ):
        if view_index != 0:
            raise ValueError("SoM is only defined on the main view")
        all_ids = list(range(1, len(points) + 1))
        if groups is None:
            n = num_anchors if num_anchors is not None else 2
            groups = [all_ids for _ in range(n)]
        if len(groups) not in (2, 3) or any(
            not g or not set(g) <= set(all_ids) for g in groups
        ):
            raise ValueError("Invalid candidate groups")
        img = render_som(rgb, mask, points)
        if out is not None:
            cv2.imwrite(str(out), img[:, :, ::-1])
        ungrouped = all(list(g) == all_ids for g in groups)
        if ungrouped:
            constraints = f"Pick {len(groups)} distinct integer IDs from {all_ids}."
        else:
            constraints = " ".join(
                f"p{i + 1} must be one of {list(group)}." for i, group in enumerate(groups)
            )
        prompt = (
            f"Choose numbered yellow dots on this object. {description} {constraints} "
            f"Return one JSON object whose keys are p1 through p{len(groups)} and values "
            "are distinct integer IDs. No coordinates, alternatives or explanations."
        )
        for _ in range(2):
            raw = self._query(img, prompt, groups)
            for match in re.finditer(r"\{[^{}]+\}|\[\s*\d+(?:\s*,\s*\d+)+\s*\]", raw):
                try:
                    ids = json.loads(match.group())
                except ValueError:
                    continue
                if isinstance(ids, dict):
                    if set(ids) != {f"p{i + 1}" for i in range(len(groups))}:
                        continue
                    ids = [ids[f"p{i + 1}"] for i in range(len(groups))]
                if (
                    all(type(i) is int for i in ids)
                    and len(ids) == len(groups) == len(set(ids))
                    and all(i in g for i, g in zip(ids, groups))
                ):
                    return ids
            prompt += " Invalid reply. " + constraints
        raise ValueError("VLM did not return valid discrete IDs")


def strict_json(text):
    def parse(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Repeated JSON field")
        return result

    def reject(value):
        raise ValueError(value)

    obj = json.loads(text, object_pairs_hook=parse, parse_constant=reject)
    if type(obj) is not dict:
        raise ValueError("Expected one JSON object")
    return obj
