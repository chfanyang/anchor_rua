"""Pure RGB execution context for the small semantic script. All dimensions in local frames."""

import inspect
from dataclasses import asdict, dataclass, replace
from queue import SimpleQueue

import cv2
import numpy as np

from ..agent.diagnostics import mouth_center, overlay, pixel
from ..agent.runtime_patcher import RuntimePatcher
from ..core.primitives import ReprojectionGuard, RuntimeInterrupt
from ..core.rgb_geometry import StereoFailure, survey_once_more
from ..core.types import rotate, translate
from .pour_binding import bind_pour, survey_target
from .pour_liquid_into_cup import pour


@dataclass(frozen=True)
class Settings:
    contour_extra_px: int = 0
    retry_contour: bool = False
    snap_support_px: float = 0.0
    return_step_deg: float = 3.0
    pour_step_deg: float = 1.0
    hold_steps: int = 42
    pretilt_deg: float = 75.0
    dry_tilt_deg: float = 65.0
    dry_step_deg: float = 3.0
    max_deg: float = 132.0
    upright_deg: float = 28.0
    transfer_clearance_mm: float = 18.0
    lip_clearance_mm: float = 43.0
    gap_delta_mm: float = 0.0
    retreat_delta_mm: float = 0.0
    approach_clearance_delta_m: float = 0.0
    local_offset_xyz: tuple = (0.0, 0.0, 0.0)


def survey(adapter, client, disabled, store, out, report, settings):
    head = adapter.get_rgb_observations()["cam_head"]
    uv = survey_target(client, head)
    attempts = report["survey_attempts"] = []

    def process(views, index):
        report["views"] = {
            v.name: dict(K=v.K.tolist(), T=v.T_world_from_cam_cv.tolist()) for v in views
        }
        base = out / f"survey_{index}"
        base.mkdir()
        for v in views:
            cv2.imwrite(str(base / (v.name + ".png")), v.rgb[:, :, ::-1])
        for extra in dict.fromkeys((0, settings.contour_extra_px)):
            for k in ("segment", "routing", "openings"):
                report.pop(k, None)
            try:
                ex, _, _ = bind_pour(
                    adapter,
                    views,
                    client,
                    disabled,
                    store,
                    base,
                    report,
                    contour_extra_px=extra,
                    snap_support_px=settings.snap_support_px,
                    retry_contour=settings.retry_contour and index > 0,
                )
                attempts[-1]["band_extra_px"] = extra
                ex.parts = {
                    ("bottle", "neck"): ex.parts["cup", "neck"],
                    ("bottle", "rim"): ex.parts["cup", "rim"],
                    ("cup", "rim"): ex.parts["bowl", "center"],
                }
                ex.frames.clear()
                return ex
            except StereoFailure as exc:
                attempts[-1].setdefault("band_rejects", []).append(str(exc))
                if extra == settings.contour_extra_px or not any(
                    k in str(exc) for k in ("anchor domain", "support mismatch", "epipolar support")
                ):
                    raise

    return survey_once_more(
        lambda aim: adapter.capture_multi_view("right", target_uv=aim),
        process,
        uv,
        head.K[:2, 2],
        attempts,
    )[1]


class Appearance:
    """Register the segmented target patch to the live head image. Ignore ambiguous occlusions."""

    def __init__(self, view, mask, center):
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        self.patch = view.rgb[y : y + h, x : x + w].copy()
        self.offset = pixel(center, view) - [x, y]
        self.score = None

    def locate(self, view, predicted):
        x, y = np.rint(predicted - self.offset).astype(int)
        h, w = self.patch.shape[:2]
        x0, y0 = max(0, x - 110), max(0, y - 110)
        crop = view.rgb[y0 : y + h + 110, x0 : x + w + 110]
        if any(a < b for a, b in zip(crop.shape, self.patch.shape)):
            return None
        grid = cv2.matchTemplate(crop, self.patch, cv2.TM_CCOEFF_NORMED)
        _, self.score, _, peak = cv2.minMaxLoc(grid)
        if self.score < 0.80:
            return None
        return self.offset + peak + [x0, y0]


class PourMotion:
    arm = "left"

    def __init__(
        self,
        ex,
        settings,
        client,
        disabled,
        model,
        store,
        out,
        report,
        *,
        guard=True,
        commands=None,
        checkpoint=None,
        script=None,
    ):
        self.ex, self.adapter = ex, ex.adapter
        self.client, self.disabled, self.store = client, disabled, store
        self.out, self.report = out, report
        self.settings = settings
        self.checkpoint = checkpoint or (lambda stage: None)
        self.grasp = self.rim = self.receiver = self.level = None
        self.commands = commands if commands is not None else SimpleQueue()
        self.guard = ReprojectionGuard(
            self.measure if guard else None, 20.0, self.commands, interrupt=True
        )
        self.patcher = RuntimePatcher(
            model, script or inspect.getsource(pour), report.setdefault("events", [])
        )
        self.ex.servo = self.servo
        self.last_view = None
        self.tracker = None
        self.last_err = None
        self.stage = "survey"
        self.history = report["history"] = []
        self.report["trajectory"] = []
        self.report["frozen_parameters"] = asdict(settings)
        self.report["nominal_hover_mm"] = None
        self.relocks = 0

    def frame(self, obj, part):
        f = self.ex.frame(obj, part, self.arm)
        if obj == "cup":
            self.receiver = f
            self.ex.obstacles[obj] = f
            self.tracker = Appearance(self.ex.views[0], self.ex.receiver_mask, f.T[:3, 3])
            self.report["nominal_hover_mm"] = self.hover * 1000
            self.snapshot("survey")
        elif part == "rim":
            self.rim = f
        else:
            if f.scale.W > self.ex.max_width:
                raise ValueError("INFEASIBLE_WIDTH")
            self.grasp = f

    @property
    def hover(self):
        return (
            self.rim.scale.H
            + self.settings.transfer_clearance_mm / 1000
            + self.settings.approach_clearance_delta_m
        )

    @property
    def current(self):
        return self.ex.current(self.rim, self.arm) if self.ex.chain.held(self.arm) else self.rim.T

    @property
    def height(self):
        return float((self.current[:3, 3] - self.receiver.T[:3, 3]) @ self.grasp.T[:3, 2])

    def snapshot(self, label, *, live=True):
        view = self.adapter.get_rgb_observations()["cam_head"] if live else self.last_view
        frames = [(self.rim, self.current), (self.receiver, self.receiver.T)]
        held = self.ex.chain.held(self.arm)
        frames.append((self.grasp, self.ex.current(self.grasp, self.arm) if held else self.grasp.T))
        overlay(
            self.out / (label + ".png"),
            view,
            frames,
            self.adapter.get_ee_pose(self.arm),
            self.adapter.fingers(self.arm),
            self.stage,
            self.adapter.action_count,
            self.last_err,
            self.adapter.action_count >= 400,
        )

    def measure(self):
        view = self.adapter.guard_view()
        if view is self.last_view:
            return None
        self.last_view = view
        center = self.receiver.T[:3, 3]
        predicted = pixel(center, view)
        observed = self.tracker.locate(view, predicted)
        if observed is None:
            self.report["occluded_samples"] = self.report.get("occluded_samples", 0) + 1
            return None
        self.last_err = float(np.linalg.norm(observed - predicted))
        if self.last_err > self.guard.drift_thresh_px:
            self.snapshot("drift_before", live=False)
            self.comparison("drift_before", view, predicted, observed)
        return view, center, observed

    def comparison(self, label, view, pred, seen):
        path = self.out / (label + ".png")
        img = cv2.imread(str(path))
        xy = lambda p: tuple(np.rint(p).astype(int))
        cv2.arrowedLine(img, xy(pred), xy(seen), (0, 220, 255), 2)
        cv2.drawMarker(img, xy(seen), (10, 255, 10), cv2.MARKER_CROSS, 16, 2)
        cv2.imwrite(str(path), img)

    def refresh(self, observed):
        self.relocks += 1
        if self.relocks > 2:
            raise RuntimeError("Repeated drift, paused")
        path = self.out / f"relock_{self.relocks}"
        path.mkdir()
        log = self.report.setdefault("relocalizations", [])
        detail = {}
        log.append(detail)
        frames = self.adapter.get_rgb_observations()
        views = [frames[n] for n in ("cam_head", "cam_right_wrist")]
        f, mask = bind_pour(
            self.adapter,
            views,
            self.client,
            self.disabled,
            self.store,
            path,
            detail,
            contour_extra_px=self.settings.contour_extra_px,
            snap_support_px=self.settings.snap_support_px,
            retry_contour=self.settings.retry_contour,
            receiver_only=True,
        )
        self.last_err = float(np.linalg.norm(pixel(f.T[:3, 3], views[0]) - observed))
        if self.last_err > 12:
            raise StereoFailure("Stereo re-lock disagrees with measured displacement")
        self.tracker = Appearance(views[0], mask, f.T[:3, 3])
        self.ex.frames["cup", "rim"] = self.ex.obstacles["cup"] = f
        self.receiver = f
        detail["residual_px"] = self.last_err
        self.snapshot("drift_after")
        self.comparison("drift_after", views[0], pixel(f.T[:3, 3], views[0]), observed)
        return f

    def servo(self, src, dst, goal, arm):
        def mouth(T):
            return T[:3, 3] + T[:3, 0] * self.rim.scale.L * 0.5

        cam = self.adapter.get_rgb_observations()["cam_head"]
        pred = pixel(mouth(self.current), cam)
        seen = mouth_center(cam, pred, min_chroma=(4, 4))
        if seen is None or np.linalg.norm(seen - pred) > 15:
            if src != "ee":
                return cam, pred, None
            cam = self.ex.views[0]
            seen = mouth_center(cam, pred, min_chroma=(4, 4))
            if seen is None:
                raise StereoFailure("Missing survey opening")
        if src == "ee":
            return (
                cam,
                pixel(goal[:3, 3], cam) + seen - pred,
                pixel(self.adapter.get_ee_pose(arm)[:3, 3], cam),
            )
        return cam, pixel(mouth(goal), cam), seen

    def run(self, stage, op):
        self.stage = self.report["stage"] = stage
        self.checkpoint(stage)
        # Always read fresh RGB at a boundary, including paused external changes.
        self.adapter.get_rgb_observations()
        while not self.adapter.ended:
            try:
                self.guard.poll()
                result = op()
                if result is not None and not result.ok and not self.adapter.ended:
                    raise RuntimeError(result.error)
                break
            except RuntimeInterrupt as event:
                self.patcher.handle(event, stage, self)
                if event.event_type == "DRIFT_DETECTED" and self.level is not None:
                    # Resume later strokes at the same local displacement, with the held transform unchanged.
                    self.recenter()
        self.history.append(
            dict(stage=stage, step=self.adapter.action_count, drift_px=self.last_err)
        )
        self.report.update(guard_samples=self.guard.samples, parameters=asdict(self.settings))
        if stage in ("lift", "hover", "gap", "pour", "return"):
            self.snapshot(stage)
        print(stage, self.adapter.action_count, flush=True)

    def recenter(self):
        shift = self.receiver.T[:3, 3] - self.aligned_to
        goal = self.current.copy()
        goal[:3, 3] += shift
        result = self.ex.align(
            self.rim,
            self.receiver,
            np.linalg.inv(self.receiver.T) @ goal,
            self.arm,
            visual_servo=False,
            guard=self.guard,
        )
        if not result.ok:
            raise RuntimeError(result.error)
        self.aligned_to = self.receiver.T[:3, 3].copy()

    def grip(self, action):
        self.run(action, lambda: self.ex.grip(action, self.arm, self.grasp))

    def align(self, src, dst):
        if (src, dst) not in (("ee", "grasp"), ("rim", "receiver")):
            raise ValueError("Invalid semantic binding")
        if src == "ee":
            self.run(
                "approach", lambda: self.ex.align("ee", self.grasp, arm=self.arm, guard=self.guard)
            )
            return

        def transfer():
            rel = np.eye(4)
            target = self.receiver.T
            rel[:3, :3] = target[:3, :3].T @ self.rim.T[:3, :3]
            rel[:3, 3] = target[:3, :3].T @ np.array([0.0, 0.0, self.hover])
            scale = self.receiver.scale
            rel[:3, 3] += np.array(self.settings.local_offset_xyz) * [scale.L, scale.W, scale.H]
            return self.ex.align(self.rim, self.receiver, rel, self.arm, guard=self.guard)

        self.run("hover", transfer)
        aligned = self.current
        self.aligned_to = self.receiver.T[:3, 3].copy()
        self.report.update(
            hover_xy_error_mm=float(np.linalg.norm(aligned[:2, 3] - self.aligned_to[:2]) * 1000),
            safe_hover_mm=self.height * 1000,
        )
        T = aligned.copy()
        up = self.grasp.T[:3, 2]
        side = np.cross(up, T[:3, 0])
        side /= np.linalg.norm(side)
        T[:3, :3] = np.column_stack([np.cross(side, up), side, up])
        self.level = replace(self.rim, obj="level", T=T)

    def drive(self, src, ref, stage):
        moving = "ee" if src == "ee" else self.rim
        progress = 0.0
        held = 0

        def stroke():
            nonlocal progress, held
            p = self.settings
            gap = (self.report["parameters_rgb"]["gap_mm"] + p.gap_delta_mm) / 1000
            if not 0.025 <= gap <= 0.045:
                raise ValueError("Unsafe low gap")
            if stage == "hold":
                q = self.adapter.joints(self.arm)
                while held < p.hold_steps and not self.adapter.ended:
                    self.guard.poll()
                    self.adapter.command_joints(self.arm, q)
                    held += 1
                return
            sweep = p.max_deg - p.pretilt_deg
            angles = {
                "dry_tilt": (-p.dry_tilt_deg, p.dry_step_deg),
                "pretilt": (p.dry_tilt_deg - p.pretilt_deg, p.pour_step_deg),
                "pour": (-sweep, p.pour_step_deg),
                "reverse": (sweep, p.return_step_deg),
                "return": (p.pretilt_deg - p.upright_deg, p.return_step_deg),
            }
            if stage in angles:
                amount, step = angles[stage]
                self.ex.rotation_step = np.deg2rad(step)
                motion = rotate("v", np.deg2rad(amount) - progress)
            else:
                z = self.height
                dist = {
                    "descend": -(self.grasp.scale.h_top + self.ex.clear_margin) - progress,
                    "lift": self.receiver.T[2, 3] + self.hover - self.current[2, 3],
                    "lower": max(p.lip_clearance_mm / 1000, gap) - z,
                    "backoff": (self.report["parameters_rgb"]["backoff_mm"] + p.retreat_delta_mm)
                    / 1000
                    - progress,
                    "gap": gap - z,
                    "raise": self.hover - z,
                }[stage]
                motion = translate("u" if stage == "backoff" else "w", dist)
            before = self.current.copy()
            step = self.ex.rotation_step if stage in angles else 0.008
            count = max(1, int(np.ceil(abs(motion.amount) / step)))

            def record(arm, src, goal, tcp):
                nonlocal progress, before
                progress += motion.amount / count
                if stage == "pour":
                    now = self.current
                    angle = np.rad2deg(
                        np.arccos(
                            np.clip((np.trace(now[:3, :3] @ before[:3, :3].T) - 1) / 2, -1, 1)
                        )
                    )
                    self.report["trajectory"].append(
                        dict(
                            step=self.adapter.action_count,
                            angle_deg=float(angle),
                            rim_m=now[:3, 3].tolist(),
                            tcp_m=self.adapter.get_ee_pose(arm)[:3, 3].tolist(),
                        )
                    )
                    before = now.copy()

            self.ex.observer = record
            try:
                return self.ex.drive(moving, getattr(self, ref), motion, self.arm, guard=self.guard)
            finally:
                self.ex.observer = None

        self.run(stage, stroke)
        if stage == "gap":
            self.report["low_gap_mm"] = self.height * 1000
            if not 25 <= self.report["low_gap_mm"] <= 45:
                raise RuntimeError("Low clearance outside operating interval")
        if stage == "pour" and self.report["trajectory"]:
            self.report["measured_step_deg"] = float(
                np.mean([p["angle_deg"] for p in self.report["trajectory"]])
            )
