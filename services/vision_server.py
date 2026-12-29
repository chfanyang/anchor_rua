"""Local, persistent Grounding DINO + SAM3 + DINOv3 service."""

import argparse
import os
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from PIL import Image

from .vision_client import image, pack, png, unpack


class Models:
    def __init__(self):
        from transformers import (
            AutoModel,
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Sam3Model,
            Sam3Processor,
        )

        self.device = os.environ.get("VISION_DEVICE", "cuda")
        self.cache = OrderedDict()
        self.vlm = None
        if self.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(float(os.getenv("VISION_FRACTION", ".45")))

        def load(cls, model, **kwargs):
            return (
                cls.from_pretrained(os.environ[model], local_files_only=True, **kwargs)
                .eval()
                .to(self.device)
            )

        self.dino = load(AutoModel, "DINO_PATH")
        print("DINOv3 ready", flush=True)
        self.sp = Sam3Processor.from_pretrained(os.environ["SAM_PATH"], local_files_only=True)
        self.sam = load(Sam3Model, "SAM_PATH")
        print("SAM3 ready", flush=True)
        self.gp = AutoProcessor.from_pretrained(os.environ["GROUNDING_PATH"], local_files_only=True)
        self.ground = load(AutoModelForZeroShotObjectDetection, "GROUNDING_PATH")
        print("Grounding DINO ready", flush=True)

    @torch.inference_mode()
    def segment(self, rgb, text, top_k=1):
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("Invalid candidate count")
        im = Image.fromarray(rgb)
        h, w = rgb.shape[:2]
        inp = self.gp(images=im, text=text.rstrip(".") + ".", return_tensors="pt").to(self.device)
        out = self.ground(**inp)
        res = self.gp.post_process_grounded_object_detection(
            out, input_ids=inp.input_ids, threshold=0.10, text_threshold=0.15, target_sizes=[(h, w)]
        )[0]
        hints = []
        for k in res["scores"].argsort(descending=True)[:top_k].tolist():
            box = res["boxes"][k].float().tolist()
            hints.append((box, float(res["scores"][k])))
        # Unprompted SAM proposals cover missed detections and ambiguous box hints.
        candidates = []
        for box, confidence in [*hints, (None, 0.0)]:
            hint = dict(input_boxes=[[box]], input_boxes_labels=[[1]]) if box else {}
            inputs = self.sp(images=im, text=text, return_tensors="pt", **hint).to(self.device)
            outputs = self.sam(**inputs)
            result = self.sp.post_process_instance_segmentation(
                outputs,
                threshold=0.08 if top_k == 1 else 0.025,
                mask_threshold=0.5,
                target_sizes=[(h, w)],
            )[0]
            for k in result["scores"].argsort(descending=True)[:top_k].tolist():
                mask = result["masks"][k].cpu().numpy().astype(bool)
                if mask.sum() <= 32:
                    continue
                x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
                candidates.append(
                    (
                        mask,
                        dict(
                            bbox=[x, y, x + bw, y + bh],
                            score=float(result["scores"][k]),
                            grounding_box=box,
                            grounding_score=confidence,
                            box_prompt=bool(box),
                        ),
                    )
                )
            if candidates and top_k == 1:
                break
        selected = []
        for m, meta in sorted(candidates, key=lambda p: p[1]["score"], reverse=True):
            if any((m & prev).sum() > 0.85 * (m | prev).sum() for prev, _ in selected):
                continue
            selected.append((m, meta))
            if len(selected) == top_k:
                break
        if not selected:
            raise ValueError(f"Missing SAM3 mask for {text}")
        records = [dict(mask=png(m), **meta) for m, meta in selected]
        return records[0] if top_k == 1 else {"candidates": records}

    def tokens(self, rgb, mask):
        # Use a padded crop, preserving aspect ratio. Cache only patch grids.
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        pad = max(8, int(max(w, h) * 0.2))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        crop = rgb[y0 : y + h + pad, x0 : x + w + pad]
        height, width = crop.shape[:2]
        key = (x0, y0, crop.shape, crop.tobytes())
        if key not in self.cache:
            ph, pw = [max(6, round(36 * n / max(height, width))) for n in (height, width)]
            pixels = (
                cv2.resize(crop, (pw * 16, ph * 16), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                / 255
            )
            pixels = (pixels - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
            inputs = torch.tensor(pixels, device=self.device).permute(2, 0, 1)[None]
            hidden = self.dino(pixel_values=inputs).last_hidden_state[:, -ph * pw :, :]
            self.cache[key] = hidden.transpose(1, 2).reshape(1, -1, ph, pw)
            if len(self.cache) > 12:
                self.cache.popitem(last=False)
        return self.cache[key], np.float32([x0, y0]), np.float32([width, height])

    @torch.inference_mode()
    def features(self, rgb, mask, coords):
        t, start, size = self.tokens(rgb, mask)
        xy = (np.asarray(coords, dtype=np.float32) - start + 0.5) * 2 / size - 1
        grid = torch.tensor(xy[None, None], device=self.device)
        feats = F.grid_sample(t, grid, mode="bilinear", align_corners=False, padding_mode="border")
        return F.normalize(feats[0, :, 0, :].T, dim=1)

    @torch.inference_mode()
    def select(self, rgb, prompt, choices=None):
        if self.vlm is None:
            from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

            path = os.environ["LOCAL_VLM_PATH"]
            self.vp = AutoProcessor.from_pretrained(path, local_files_only=True)
            self.vlm = (
                Qwen3_5ForConditionalGeneration.from_pretrained(
                    path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
                )
                .eval()
                .to(self.device)
            )
        messages = [
            dict(
                role="user",
                content=([dict(type="image", image=Image.fromarray(rgb))] if rgb is not None else [])
                + [dict(type="text", text=prompt)],
            )
        ]
        x = self.vp.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to(self.device)
        options = {}
        if choices:
            # Closed JSON grammar for offline proposals. Qwen scores all valid branches.
            tok = self.vp.tokenizer
            tree = {}
            for choice in choices:
                ids = tok.encode(choice, add_special_tokens=False)
                if len(ids) >= 96:
                    raise ValueError("Choice too long")
                for i, value in enumerate(ids + [tok.eos_token_id]):
                    tree.setdefault(tuple(ids[:i]), set()).add(value)
            def allowed(batch_id, tokens):
                return sorted(tree[tuple(tokens[x.input_ids.shape[1]:].tolist())])
            options["prefix_allowed_tokens_fn"] = allowed
            options["eos_token_id"] = tok.eos_token_id
        out = self.vlm.generate(**x, max_new_tokens=96, do_sample=False, **options)
        return self.vp.decode(out[0, x.input_ids.shape[1] :], skip_special_tokens=True)


def valid_coords(mask, xy):
    if xy is None:
        return np.argwhere(mask)[:, ::-1].copy()
    coords = np.asarray(xy, dtype=float).reshape(-1, 2)
    x, y = np.rint(coords).astype(int).T
    h, w = mask.shape
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    return coords[valid][mask[y[valid], x[valid]]]


def match(models, body, line_only):
    rgb, mask = decode(body)
    line = body.get("line")
    if line_only and not line:
        raise ValueError("An epipolar segment is required")
    coords = valid_coords(mask, line if line_only else None)
    if body.get("domain") is not None:
        domain = image(body["domain"], True)
        if domain.shape != mask.shape:
            raise ValueError("Wrong search domain shape")
        coords = valid_coords(domain, coords)
    if not len(coords):
        raise ValueError("Empty epipolar intersection")
    bank = unpack(body["bank"])
    with torch.inference_mode():
        feats = models.features(rgb, mask, coords)
        keys = F.normalize(torch.as_tensor(np.atleast_2d(bank), device=feats.device), dim=1)
        values = (feats @ keys.T).max(dim=1).values.cpu().numpy()
    peak = int(values.argmax())
    # Spatial dispersion of the near-maximum cosine region, in image pixels.
    hi = coords[values >= max(values[peak] - 0.055, values[peak] * 0.9)]
    if not len(hi):
        hi = coords[[peak]]
    spread = float(np.sqrt(hi.var(0).sum()))
    heat = np.full(mask.shape, -1.0, np.float32)
    np.maximum.at(heat, tuple(np.rint(coords).astype(int)[:, ::-1].T), values)
    return dict(
        uv=coords[peak].tolist(),
        peak_score=float(values[peak]),
        spatial_spread_px=spread,
        high_score_coords=hi.tolist(),
        heatmap=pack(heat),
        samples=coords.tolist() if line_only else None,
        scores=values.tolist() if line_only else None,
    )


def decode(body):
    rgb = image(body["rgb"])
    mask = image(body["mask"], True)
    if rgb.shape[:2] != mask.shape or not mask.any():
        raise ValueError("Invalid object mask")
    return rgb, mask


@asynccontextmanager
async def lifespan(app):
    app.state.models = Models()
    yield


app = FastAPI(lifespan=lifespan)
lock = threading.Lock()


@app.post("/health")
def health():
    return dict(
        pid=os.getpid(),
        device=app.state.models.device,
        models=["Grounding-DINO", "SAM3", "DINOv3"],
        vlm_loaded=app.state.models.vlm is not None,
        api_version=2, semantic=True, model=Path(os.environ["LOCAL_VLM_PATH"]).name,
    )


@app.post("/segment")
def segment(body: dict):
    with lock:
        try:
            return app.state.models.segment(image(body["rgb"]), body["text"], body.get("top_k", 1))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@app.post("/dino_features")
def features(body: dict):
    with lock:
        rgb, mask = decode(body)
        coords = valid_coords(mask, body.get("coords"))
        if not len(coords) or (body.get("coords") is not None and len(coords) != len(body["coords"])):
            raise HTTPException(422, "Feature queries must lie in the mask")
        return dict(features=pack(app.state.models.features(rgb, mask, coords).cpu().numpy()))


@app.post("/dino_match")
def dino_match(body: dict):
    with lock:
        try:
            return match(app.state.models, body, False)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@app.post("/dino_match_epipolar")
def epipolar(body: dict):
    with lock:
        try:
            return match(app.state.models, body, True)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@app.post("/som")
def som(body: dict):
    with lock:
        return dict(text=app.state.models.select(image(body["rgb"]), body["prompt"]))


@app.post("/semantic")
def semantic(body: dict):
    import time
    choices = body.get("choices")
    if choices is not None and (not isinstance(choices, list) or not 1 <= len(choices) <= 64):
        raise HTTPException(422, "Invalid choices")
    with lock:
        start = time.monotonic()
        rgb = image(body["rgb"]) if "rgb" in body else None
        raw = app.state.models.select(rgb, body["prompt"], choices)
        return dict(text=raw, model="Qwen3.5-4B", inference_s=time.monotonic() - start)


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path)
    args = parser.parse_args()
    uvicorn.run(
        app, host="127.0.0.1", port=8765, uds=str(args.socket) if args.socket else None, workers=1
    )
