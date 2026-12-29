"""CPU contracts for cross-view association, silhouettes, isolation and recording."""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ..core.part_memory import route, route_metrics
from ..core.rgb_geometry import (
    StereoFailure,
    assess_opening,
    circular_contour,
    contour_domain,
    epipolar_band,
    rank_masks,
    stereo_match,
    survey_once_more,
    triangulate_checked,
)
from ..core.types import CameraFrame
from ..run_phase3_parallel import allocation, encode, shared_plan
from ..services.vision_client import VisionClient, png
from .test_03_part_memory import record_rgb


def camera(x):
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[:3, 3] = [x, 0.0, 1.0]
    return CameraFrame(
        str(x),
        np.full((240, 320, 3), 170, np.uint8),
        np.array([[300, 0, 160], [0, 300, 120], [0, 0, 1.0]]),
        T,
    )


class Geometry(unittest.TestCase):
    def test_mask_exclusion_and_epipolar_slab(self):
        views = camera(0), camera(0.22)
        primary = np.zeros((240, 320), bool)
        primary[105:136, 145:176] = True
        band, line = epipolar_band(views, primary, 0.0)
        self.assertAlmostEqual(line[-1][0], 160 - 66 / 0.65)
        known = np.zeros_like(band)
        known[70:170, 80:160] = True
        nested = np.zeros_like(band)
        nested[116:125, 86:96] = True
        wrong = np.zeros_like(band)
        wrong[25:48, 60:90] = True
        right = np.zeros_like(band)
        right[104:140, 52:78] = True
        best, rows = rank_masks(
            [
                dict(mask=m, score=s)
                for m, s in [(wrong, 0.99), (nested, 0.92), (known, 0.86), (right, 0.65)]
            ],
            [known],
            band,
        )
        self.assertEqual(best[1], 4)
        self.assertEqual(rows[0]["overlap_px"], 0)
        self.assertLess(rows[1]["max_iou"], 0.25)
        self.assertEqual(rows[1]["containment"], 1.0)
        self.assertFalse(rows[2]["eligible"])
        self.assertIsNone(rank_masks([dict(mask=nested, score=0.9)], [known], band)[0])

    def test_grounded_interior_outranks_clipped_distractor(self):
        a = np.zeros((120, 160), bool)
        b = a.copy()
        a[-25:, 100:150] = True
        b[30:70, 40:65] = True
        first, _ = rank_masks(
            [
                dict(mask=a, score=0.985, grounding_score=0.12),
                dict(mask=b, score=0.981, grounding_score=0.68),
            ]
        )
        self.assertEqual(first[1], 2)

    def test_height_and_upper_ring(self):
        views = camera(0), camera(0.24)
        masks = []
        # A uniform shaft continues down from the true circular opening.
        for x in (160, 70):
            mask = np.zeros((240, 320), np.uint8)
            cv2.circle(mask, (x, 92), 27, 1, -1)
            mask[92:161, x - 27 : x + 28] = 1
            masks.append(mask.astype(bool))
        fits, log = assess_opening(views, masks, [[160, 110], [75, 110]])
        self.assertTrue(log["realigned"])
        self.assertGreater(log["delta_mm"], 10.0)
        self.assertAlmostEqual(log["contour_z_m"], 0.20, delta=0.01)
        _, after = assess_opening(views, masks, [f[0] for f in fits])
        self.assertFalse(after["realigned"])
        c, disk, _ = circular_contour(views[0], masks[0])
        domain = contour_domain(masks[0], c, disk)
        self.assertTrue(domain[66, 160])
        self.assertFalse(domain[95, 160])
        self.assertFalse(domain[130, 160])

    def test_epipolar_dino_never_searches_outside_domain(self):
        views = camera(0), camera(0.24)
        mask = np.ones((240, 320), bool)
        domain = np.zeros_like(mask)
        domain[88:97, 68:74] = True
        service = Mock()
        service.dino_features.return_value = np.eye(1, 2)

        def match(rgb, m, q, line):
            x, y = np.rint(line).astype(int).T
            self.assertTrue(domain[y, x].all())
            return dict(samples=line, scores=np.ones(len(line)), peak_score=1.0)

        service.dino_match_epipolar.side_effect = match
        pair = stereo_match(
            service, views, [mask, mask], [160.0, 92.0], 0.0, [70.0, 92.0], domain=domain
        )
        self.assertAlmostEqual(pair.xyz[2], 0.2, places=3)
        with self.assertRaises(StereoFailure):
            stereo_match(service, views, [mask, mask], [160.0, 92.0], 0.0, domain=~mask)

    def test_retake_only_once(self):
        capture = Mock(return_value=(camera(0), camera(0.24)))

        def process(views, i):
            return triangulate_checked([(views[0], [160, 92]), (views[1], [70, 92 if i else 200])])

        log = []
        _, (_, error, _) = survey_once_more(capture, process, [135, 92], np.array([160, 120]), log)
        self.assertLess(error, 0.001)
        self.assertEqual(len(log), 2)
        self.assertNotEqual(log[0]["aim_uv"], log[1]["aim_uv"])
        with self.assertRaises(StereoFailure):
            survey_once_more(capture, lambda v, i: process(v, 0), [160, 120], np.array([160, 120]), [])
        self.assertEqual(capture.call_count, 4)
        with self.assertRaisesRegex(RuntimeError, "control error"):
            survey_once_more(
                capture, Mock(side_effect=RuntimeError("control error")), [150, 90], [160, 120], []
            )
        self.assertEqual(capture.call_count, 5)

    def test_flat_and_diffuse_peaks(self):
        mask = np.ones((32, 40), bool)
        rgb = np.tile(np.arange(40, dtype=np.uint8)[None, :, None] * 6, (32, 1, 3))
        h = np.full(mask.shape, 0.78)
        h[5, 6] = 0.81
        result = dict(uv=[6, 5], heatmap=h, peak_score=0.81, spatial_spread_px=2.0)
        self.assertEqual(route_metrics(result, rgb, mask)[0], "B")
        h[:] = 0.2
        h[5, 6] = 0.81
        self.assertEqual(route_metrics(result, rgb, mask)[0], "A")
        self.assertEqual(route_metrics(result, np.full_like(rgb, 107), mask)[0], "B")
        self.assertEqual(route(0.9, 10, peak_background=1.12), "B")
        self.assertEqual(route(0.3, 1, inconsistent=True), "C")


class Isolation(unittest.TestCase):
    def test_no_oversubscription(self):
        cards = {i: dict(pids={}, used=0, util=0) for i in range(6)}
        vision, workers = allocation(cards)
        self.assertEqual(len(set([vision, *workers])), 6)
        cards[vision].update(used=10240, pids={13: 10240})
        self.assertIsNone(allocation(cards))
        self.assertEqual(allocation(cards, 13), (vision, workers))
        cards[2]["pids"][24] = 12
        self.assertIsNone(allocation(cards, 13))

    def test_shared_assignment(self):
        cards = {i: dict(total=81920, used=43000 + 2000 * i, pids={i: 42000}, util=80) for i in range(8)}
        self.assertIsNone(allocation(cards))
        vision, workers = shared_plan(cards)
        self.assertEqual((vision, workers), (0, [1, 2, 3, 4, 5]))
        cards[1]["used"] = 79000
        self.assertEqual(shared_plan(cards, [vision]), [2, 3, 4, 5, 6])

    def test_transport_retry_and_top_k(self):
        client = VisionClient(timeout=3)
        self.assertGreaterEqual(client.timeout, 60.0)
        mask = np.eye(32, dtype=bool)
        payload = dict(candidates=[dict(mask=png(m)) for m in (mask, ~mask)])
        with (
            patch.object(client, "_request", side_effect=[TimeoutError(), payload]) as send,
            patch("time.sleep"),
        ):
            result = client.segment(np.zeros((32, 32, 3), np.uint8), "shape", top_k=5)
            np.testing.assert_array_equal(result[0]["mask"], mask)
            self.assertEqual(send.call_count, 2)
        with patch.object(client, "_request", side_effect=TimeoutError()) as send:
            with self.assertRaises(TimeoutError):
                client.request("/som")
            self.assertEqual(send.call_count, 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg needed")
    def test_video(self):
        native = Mock(return_value=7)
        adapter = SimpleNamespace(
            env=SimpleNamespace(take_action=native, obs_manager=SimpleNamespace(collect_freq=20))
        )
        adapter.get_rgb_observations = lambda: dict(cam_head=camera(0))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = {}
            with record_rgb(adapter, out, report):
                for i in range(4):
                    self.assertEqual(adapter.env.take_action(i), 7)
            self.assertEqual(report["video"]["frames"], 5)
            self.assertTrue((out / encode(out, report["video"])).exists())
            self.assertIs(adapter.env.take_action, native)
