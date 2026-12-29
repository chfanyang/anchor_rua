"""Phase 3 in-process reset benchmark and offline contract tests."""

import argparse
import json
import os
import time
import traceback
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path

import cv2
import numpy as np

from ..agent.vlm_client import VLMClient
from ..services.vision_client import VisionClient


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def reset_rgb_session(adapter, task, seed):
    """For soft resets, reuse the existing RGB products on identical camera prims.

    The native capture reset appends three render products on every call, but
    keeps reading the first three. Keep the simulator camera-pose reset intact.
    """
    from unittest.mock import patch

    manager = adapter.env.capture_manager
    if not manager.tiled_render_products:
        adapter.reset(task, seed)
        return
    signature = [[(cam.prim_path, tuple(cam._resolution)) for cam in row] for row in manager.cameras]

    def reuse():
        current = [
            [(cam.prim_path, tuple(cam._resolution)) for cam in row]
            for row in manager.camera_manager.cameras
        ]
        if current != signature or len(manager.tiled_render_products) != manager.num_cams:
            raise RuntimeError("RGB camera layout changed during soft reset")

    with patch.object(manager, "init_cameras", reuse):
        adapter.reset(task, seed)


def reset_layout(adapter, task, seed, report, unstable_error, attempts=3):
    """Retry only a rejected pre-action reset, never a policy attempt."""
    report["reset_attempts"] = []
    for attempt in range(1, attempts + 1):
        print("RESET", seed, "attempt", attempt, flush=True)
        try:
            reset_rgb_session(adapter, task, seed)
        except unstable_error as exc:
            report["reset_attempts"].append(str(exc))
            if attempt == attempts:
                raise
        else:
            report["reset_attempts"].append("stable")
            return


@contextmanager
def record_rgb(adapter, out, report):
    """Record the native head RGB after every action. Encoding is host-side."""
    from unittest.mock import patch

    frames = out / "video_frames"
    frames.mkdir()
    native = adapter.env.take_action
    meta = report["video"] = dict(
        camera="cam_head", fps=float(adapter.env.obs_manager.collect_freq), frames=0
    )

    def capture():
        rgb = adapter.get_rgb_observations()["cam_head"].rgb
        if not cv2.imwrite(
            str(frames / f"{meta['frames']:05d}.jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise IOError("Cannot record RGB frame")
        meta["frames"] += 1

    def observed(*args, **kwargs):
        value = native(*args, **kwargs)
        capture()
        return value

    capture()
    with patch.object(adapter.env, "take_action", observed):
        yield


def run_seed(adapter, client, seed, root, mode, *, isolated=False, record=False):
    from dataclasses import asdict

    from utils.cluttered_generator import UnStableError

    from ..agent.diagnostics import draw, survey_failure
    from ..core.config import default_archetypes, load_config
    from ..core.part_memory import PartMemory
    from ..core.primitives import PrimitiveExecutor
    from ..core.rgb_geometry import StereoFailure, survey_once_more
    from ..tasks import pour_liquid_into_cup
    from .pour_eval import PourEvaluation

    start = time.monotonic()
    cfg = load_config()
    out = root if isolated else root / f"seed_{seed}"
    bank = Path("/memory_store") if isolated else root / "memory_store"
    out.mkdir(exist_ok=isolated)
    report = dict(
        seed=seed, pid=os.getpid(), task="pour_liquid_into_cup", status="failed", task_success=False
    )
    vlm = VLMClient(mode if seed == 0 else "disabled", vision=client)
    report.update(vlm_mode=vlm.mode, vlm_calls=vlm.calls, view2_vlm_calls=0)
    memory = PartMemory(bank, default_archetypes(cfg))
    try:
        reset_layout(adapter, report["task"], seed, report, UnStableError)
        report["rgb_products"] = len(adapter.env.capture_manager.tiled_render_products)
        adapter.env.obs_manager.capture_render_passes = 3
        audit = PourEvaluation(adapter.env)
        try:
            with audit.listen(), record_rgb(adapter, out, report) if record else nullcontext():
                head = adapter.get_rgb_observations()["cam_head"]
                cv2.imwrite(str(out / "initial_head.png"), head.rgb[:, :, ::-1])
                boxes = np.asarray(
                    [client.segment(head.rgb, obj)["bbox"] for obj in ("bottle", "cup")],
                    dtype=float,
                )
                uv = boxes.reshape(-1, 2).mean(axis=0)
                report["survey_uv"] = uv.tolist()
                attempts = report["survey_attempts"] = []
                ex_holder = {}

                def capture(aim):
                    if len(attempts) > 1:
                        old = out / "first_survey"
                        old.mkdir(exist_ok=True)
                        for file in [*out.glob("*.png"), out / "progress.json"]:
                            if file.exists():
                                file.replace(old / file.name)
                        save_json(old / "observation.json", report)
                    return adapter.capture_multi_view(
                        "right", target_uv=aim, table_z=float(cfg["table_plane"]["z_m"])
                    )

                def process(views, i):
                    report["views"] = {}
                    for cam in views:
                        report["views"][cam.name] = dict(
                            K=cam.K.tolist(), T=cam.T_world_from_cam_cv.tolist()
                        )
                        if not cv2.imwrite(str(out / f"{cam.name}.png"), cam.rgb[:, :, ::-1]):
                            raise IOError(cam.name)
                    for key in ("routing", "segment"):
                        report.pop(key, None)
                    ex = PrimitiveExecutor(
                        adapter,
                        views,
                        vision=client,
                        memory=memory,
                        vlm=vlm,
                        config=cfg,
                        out_dir=out,
                        report=report,
                        strict=True,
                    )
                    # Bind initial frames during survey so StereoFailure may retry one viewpoint.
                    arm = "left"
                    side = np.array([1.0, 0.0, 0.0])
                    neck = ex.frame("bottle", "neck", arm=arm)
                    rim = ex.frame("bottle", "rim", arm=arm, task_dir_hint=side, avoid_parts=[neck])
                    cup = ex.frame("cup", "opening", arm=arm)
                    ex_holder["ex"] = ex
                    ex_holder["frames"] = (neck, rim, cup)
                    return ex

                views, ex = survey_once_more(capture, process, uv, head.K[:2, 2], attempts)
                neck, rim, cup = ex_holder["frames"]
                report["frames"] = {
                    f"{p.obj}::{p.part}": dict(
                        T=p.T.tolist(),
                        anchors=p.anchors.tolist(),
                        scale_m=asdict(p.scale) | {"H": p.scale.H},
                        reprojection_px=p.reprojection_px,
                        angles_deg=p.angles_deg,
                    )
                    for p in (neck, rim, cup)
                }
                # Reuse the just-bound frames on the first frame() call of the script without re-running VLM.
                cached = dict(ex.frames)
                orig_frame = ex.frame

                def cached_once(obj, part, *a, **kw):
                    if (obj, part) in cached:
                        return cached.pop((obj, part))
                    return orig_frame(obj, part, *a, **kw)

                ex.frame = cached_once

                def observe(arm, src, goal, tcp):
                    if src == rim and report.get("hover_xy_error_mm") is None:
                        cur = ex.current(rim, arm)
                        if np.linalg.norm(cur[:2, 3] - cup.T[:2, 3]) < 0.03:
                            report["hover_xy_error_mm"] = float(
                                np.linalg.norm(cur[:2, 3] - cup.T[:2, 3]) * 1000.0
                            )

                ex.observer = observe
                save_json(out / "progress.json", report)
                pour_liquid_into_cup.run(ex, arm="left")
                cams, poses = adapter.snapshot()
                draw(
                    out,
                    "final_overlay",
                    cams["cam_head"],
                    [
                        (neck, ex.current(neck, "left") if ex.chain.held("left") else neck.T),
                        (rim, ex.current(rim, "left") if ex.chain.held("left") else rim.T),
                        (cup, cup.T),
                    ],
                    poses["left"],
                    adapter.fingers("left"),
                )
        finally:
            report["evaluation"] = audit.finish()
            report["task_success"] = report["evaluation"]["end"]["task_success"]
            report["actions"] = report["evaluation"]["end"]["step"]
        report["bank_written"] = seed == 0 and ex.commit_memory(task_success=report["task_success"])
        passed = bool(report["task_success"] and report["actions"] <= 400)
        report["status"] = "passed" if passed else "failed"
    except Exception:
        report.update(error=traceback.format_exc(), status="failed")
        print(report["error"], flush=True)
        try:
            survey_failure(out / "failure_overlay.png", adapter, report)
        except Exception:
            pass
    finally:
        report["episode_s"] = time.monotonic() - start
        save_json(out / "report.json", report)
    routes = {
        k: [p["route"] for p in group["primary"]] for k, group in report.get("routing", {}).items()
    }
    errors = [
        p["reprojection_px"]
        for group in report.get("routing", {}).values()
        for p in group.get("stereo", [])
    ]
    summary = dict(
        seed=seed,
        status=report["status"],
        task_success=report["task_success"],
        vlm=vlm.calls,
        routes=routes,
        max_reprojection_px=max(errors, default=None),
        hover_xy_error_mm=report.get("hover_xy_error_mm"),
        end=report.get("evaluation", {}).get("end"),
        error=report.get("error", "").strip().splitlines()[-1] if report.get("error") else None,
    )
    print("RESULT", summary, flush=True)
    return summary


def main():
    from ..envs.headless import headless

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vlm", choices=["local", "mock"], default="local")
    parser.add_argument("--worker", type=int, choices=range(6))
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    if (root / "memory_store").exists():
        raise RuntimeError("Cold start requires a fresh run directory")
    client = VisionClient(os.environ.get("ANCHOR_SOCKET", "http://127.0.0.1:8765"))
    batch = dict(seeds=[], passed=False, isaac_pid=os.getpid(), vision=client.request("/health"))
    if args.worker is not None:
        store = Path("/memory_store")
        if (args.worker == 0 and any(store.iterdir())) or (
            args.worker != 0 and not (store / "index.json").is_file()
        ):
            raise RuntimeError("Unexpected memory state")
        if args.worker and not os.statvfs(store).f_flag & os.ST_RDONLY:
            raise RuntimeError("Worker requires read-only memory")
        if batch["vision"].get("api_version") != 2:
            raise RuntimeError("Update vision server")
        with headless("pour_liquid_into_cup", seed_dir=0, local_ik=True) as adapter:
            row = run_seed(adapter, client, args.worker, root, "local", isolated=True, record=True)
            save_json(root / "worker.json", row)
        return
    with headless("pour_liquid_into_cup", seed_dir=0, local_ik=True) as adapter:
        for seed in range(6):
            row = run_seed(adapter, client, seed, root, args.vlm, record=args.record)
            batch["seeds"].append(row)
            save_json(root / "partial.json", batch)
            if seed == 0 and not (root / "memory_store" / "index.json").is_file():
                print("Cold start unsuccessful. No prototypes to evaluate.", flush=True)
                break
        batch["passed"] = len(batch["seeds"]) == 6 and all(
            r["status"] == "passed"
            and (sum(r["vlm"].values()) == 0 if r["seed"] else r["vlm"]["real"] > 0)
            for r in batch["seeds"]
        )
        save_json(root / "batch.json", batch)


if __name__ == "__main__":
    main()


class ContractTests(unittest.TestCase):
    def test_soft_reset_keeps_products_only_for_identical_cameras(self):
        from unittest.mock import Mock

        cam = Mock(prim_path="head", _resolution=(640, 480))
        adapter = Mock()
        cap = adapter.env.capture_manager
        cap.cameras = cap.camera_manager.cameras = [[cam]]
        cap.tiled_render_products = [object()]
        cap.num_cams = 1
        adapter.reset.side_effect = lambda *_: cap.init_cameras()
        reset_rgb_session(adapter, "task", 1)
        cap.init_cameras.assert_not_called()
        cap.camera_manager.cameras = [[Mock(prim_path="other", _resolution=(640, 480))]]
        with self.assertRaises(RuntimeError):
            reset_rgb_session(adapter, "task", 2)
        cap.init_cameras.assert_not_called()

    def test_openai_som_payload(self):
        from io import BytesIO
        from unittest.mock import patch

        mask = np.ones((40, 50), bool)
        dots = np.array([(i * 3, 15) for i in range(1, 11)])
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        stub = VLMClient("openai", base_url="https://example.invalid/v1", model="unit", api_key="unit")
        result = dict(choices=[dict(message=dict(content='{"p1": 2, "p2": 10}'))])
        with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(result).encode())) as send:
            ids = stub.select_som_anchors(
                rgb, mask, dots, [list(range(1, 6)), list(range(6, 11))], "right"
            )
        request = send.call_args.args[0]
        self.assertEqual(ids, [2, 10])
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        body = json.loads(request.data)
        self.assertEqual(len(body["messages"]), 1)
        text, image = body["messages"][0]["content"]
        self.assertNotIn("memory_store", text["text"])
        self.assertTrue(image["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_reset_retry_same_layout_only(self):
        from unittest.mock import Mock

        adapter = Mock()
        adapter.env.capture_manager.tiled_render_products = []
        adapter.reset.side_effect = [ValueError("unstable"), None]
        report = {}
        reset_layout(adapter, "pour", 4, report, ValueError)
        self.assertEqual([c.args for c in adapter.reset.call_args_list], [("pour", 4)] * 2)
        self.assertEqual(report["reset_attempts"], ["unstable", "stable"])
        adapter.reset.side_effect = RuntimeError("unrelated")
        with self.assertRaises(RuntimeError):
            reset_layout(adapter, "pour", 4, report, ValueError)

    def test_thresholds(self):
        from ..core.part_memory import route

        self.assertEqual(
            [route(*p) for p in [(None, None), (0.54, 0), (0.55, 18), (0.55, 18.01)]], list("CCAB")
        )

    def test_som_discrete_and_main_only(self):
        mask = np.ones((40, 50), bool)
        points = np.array([(i * 3, 15) for i in range(1, 11)])
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        args = rgb, mask, points, [list(range(1, 6)), list(range(6, 11))], "select"
        mock = VLMClient("mock", mock=lambda *_: [1, 9])
        self.assertEqual(mock.select_som_anchors(*args), [1, 9])
        with self.assertRaises(ValueError):
            mock.select_som_anchors(*args, view_index=1)
        self.assertEqual(mock.calls, dict(real=0, mock=1))
        with self.assertRaises(ValueError):
            VLMClient("mock", mock=lambda *_: [6, 1]).select_som_anchors(*args)
        mask[15, 3] = False
        with self.assertRaises(ValueError):
            mock.select_som_anchors(*args)

    def test_bank_commit_and_bound(self):
        import tempfile

        from ..core.part_memory import (
            AnchorVisualSpec,
            Archetype,
            PartMemory,
            PartMemoryEntry,
        )

        with tempfile.TemporaryDirectory() as d:
            prior = Archetype("shaft")
            mem = PartMemory(d, [prior], capacity=3)

            def entry():
                return PartMemoryEntry(
                    "tool::stem", prior, [AnchorVisualSpec(np.eye(2), (i, 0.0)) for i in range(2)]
                )

            self.assertFalse(mem.commit([entry()], task_success=False))
            self.assertFalse(list(Path(d).iterdir()))
            for _ in range(4):
                mem.commit([entry()], task_success=True)
            reloaded = PartMemory(d)
            self.assertIsNone(reloaded.lookup("new::stem", "shaft")[0])
            item, _ = reloaded.lookup("tool::stem", "shaft")
            self.assertEqual(item.anchors[1].dino_feats.shape, (3, 2))
            self.assertEqual(item.success_count, 4)
            self.assertEqual(len(list(Path(d).glob("*.npy"))), 2)

    def test_normalized_geometry_and_scale(self):
        from ..core.part_memory import Archetype, MaskPCA
        from ..core.rgb_geometry import mask_chord
        from ..core.types import PartScale

        a = np.zeros((100, 120), bool)
        b = a.copy()
        a[10:51, 10:31] = True
        b[10:91, 40:81] = True
        pos = MaskPCA(b).restore(MaskPCA(a).canonical([15, 20]))
        np.testing.assert_allclose(pos, [50, 30])
        ab = mask_chord(b, pos)
        self.assertAlmostEqual(np.linalg.norm(ab[1] - ab[0]), 41, delta=0.5)
        prior = Archetype("x", residual_alpha_u=0.5, residual_vw_rpy=(1, 2, 0, 0, 0))
        delta, _ = prior.metric_offset(PartScale(0.2, 0.03, 0.2, 0.1))
        np.testing.assert_allclose(delta, [0.1, 0.03, 0.6])

    def test_contour_avoidance(self):
        from ..core.part_memory import contour_choice

        pts = np.array([[40, 20], [39, 15], [39, 25]])
        effector = np.zeros((60, 60), bool)
        effector[19:22, 39:42] = True
        args = pts, np.array([20, 20]), np.array([1, 0])
        self.assertEqual(contour_choice(*args)[0], 0)
        self.assertEqual(contour_choice(*args, [effector], lambda xy: [1, 0, 1])[0], 2)
        with self.assertRaises(ValueError):
            contour_choice(*args, [np.ones_like(effector)])

    def test_epipolar_slab(self):
        from ..core.rgb_geometry import sample_epipolar_segment, triangulate_points
        from .test_geometry import camera

        first, second = camera(0), camera(0.35)
        line = sample_epipolar_segment([320, 240], first, second, ([0, 0, 1], -1.0), num_samples=11)
        pts = [triangulate_points([(first, [320, 240]), (second, uv)])[0] for uv in line]
        np.testing.assert_allclose(np.array(pts)[:, 2], np.linspace(1, 1.4, 11))
        np.testing.assert_allclose(np.array(line)[:, 1], 240)

    def test_textureless_route_b(self):
        import tempfile
        from types import SimpleNamespace

        from ..core.part_binding import primary_select
        from ..core.part_memory import (
            AnchorVisualSpec,
            Archetype,
            PartMemory,
            PartMemoryEntry,
        )

        mask = np.zeros((120, 80), bool)
        mask[10:110, 10:70] = True

        # Ambiguous wide plateau with a deliberately incorrect argmax.
        def flat(*_):
            return dict(uv=[20, 30], peak_score=0.97, spatial_spread_px=34.0, heatmap=mask.astype(float))

        with tempfile.TemporaryDirectory() as d:
            shape = Archetype("flat")
            mem = PartMemory(d, [shape])
            mem.commit(
                [
                    PartMemoryEntry(
                        "paper::face",
                        shape,
                        [AnchorVisualSpec(np.eye(2), (0.0, x)) for x in (0.5, -0.5)],
                    )
                ],
                task_success=True,
            )
            log = {}
            vlm = VLMClient("disabled")
            view = SimpleNamespace(
                rgb=np.zeros((*mask.shape, 3), np.uint8),
                K=np.array([[300.0, 0.0, 40.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]]),
            )
            result, routes, *_ = primary_select(
                mem,
                "paper::face",
                "flat",
                SimpleNamespace(dino_match=flat),
                vlm,
                view,
                mask,
                out=Path(d),
                log=log,
            )
            self.assertEqual(routes, ["B", "B"])
            self.assertEqual([x["route"] for x in log["primary"]], ["B", "B"])
            np.testing.assert_allclose(np.array(result)[:, 1], 60, atol=1)
            self.assertEqual(sum(vlm.calls.values()), 0)
