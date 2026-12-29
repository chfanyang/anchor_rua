"""RGB-only HTTP transport over loopback or a private Unix socket."""

import base64
import http.client
import json
import socket
import time
from urllib.parse import urlsplit

import cv2
import numpy as np


def png(rgb):
    pixels = rgb[:, :, ::-1] if rgb.ndim == 3 else rgb.astype(np.uint8) * 255
    ok, buf = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError("PNG encode")
    return base64.b64encode(buf).decode("ascii")


def image(data, mask=False):
    a = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), 0 if mask else 1)
    if a is None:
        raise ValueError("Invalid PNG")
    return a > 0 if mask else a[:, :, ::-1].copy()


def pack(values):
    a = np.asarray(values, dtype="<f2", order="C")
    return dict(shape=a.shape, values=base64.b64encode(a.tobytes()).decode("ascii"))


def unpack(data):
    return (
        np.frombuffer(base64.b64decode(data["values"]), "<f2").reshape(data["shape"]).astype(np.float32)
    )


class UnixHTTP(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class VisionClient:
    def __init__(self, endpoint="http://127.0.0.1:8765", timeout=180):
        self.endpoint = endpoint
        self.timeout = max(60, timeout)

    def request(self, path, **kw):
        attempts = 1 if path in ("/som", "/semantic") else 3
        for n in range(attempts):
            try:
                return self._request(path, **kw)
            except (ConnectionError, TimeoutError, http.client.IncompleteRead):
                if n + 1 == attempts:
                    raise
                time.sleep(0.25 * 2**n)

    def _request(self, path, **kw):
        if self.endpoint.startswith("/"):
            conn = UnixHTTP("localhost", timeout=self.timeout)
            conn.path = self.endpoint
        else:
            url = urlsplit(self.endpoint)
            if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("Vision service must be local")
            conn = http.client.HTTPConnection(url.hostname, url.port, timeout=self.timeout)
        try:
            conn.request(
                "POST", path, json.dumps(kw, allow_nan=False), {"Content-Type": "application/json"}
            )
            response = conn.getresponse()
            raw = response.read()
            if response.status in (502, 503, 504):
                raise ConnectionError(f"HTTP {response.status}")
            if response.status != 200:
                raise RuntimeError(f"{path} HTTP {response.status} {raw[:350]!r}")
            return json.loads(raw)
        finally:
            conn.close()

    def segment(self, rgb, text, top_k=1):
        r = self.request("/segment", rgb=png(rgb), text=text, top_k=top_k)
        if top_k > 1:
            return [dict(row, mask=image(row["mask"], True)) for row in r["candidates"]]
        r["mask"] = image(r["mask"], True)
        return r

    def dino_features(self, rgb, mask, coords=None):
        r = self.request(
            "/dino_features",
            rgb=png(rgb),
            mask=png(mask),
            coords=None if coords is None else np.asarray(coords).tolist(),
        )
        return unpack(r["features"])

    def _match(self, rgb, mask, bank, line=None, domain=None):
        r = self.request(
            "/dino_match" if line is None else "/dino_match_epipolar",
            rgb=png(rgb),
            mask=png(mask),
            bank=pack(bank),
            domain=None if domain is None else png(domain),
            line=None if line is None else np.asarray(line).tolist(),
        )
        r["heatmap"] = unpack(r["heatmap"])
        return r

    def dino_match(self, rgb, mask, bank, *, domain=None):
        return self._match(rgb, mask, bank, domain=domain)

    def dino_match_epipolar(self, rgb, mask, query, segment):
        return self._match(rgb, mask, query, segment)
