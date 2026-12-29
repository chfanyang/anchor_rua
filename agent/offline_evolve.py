"""Offline only. Candidate proposals are data. Promotion requires native qualification."""

import json
import os
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .diagnostics import archived_failure
from .vlm_client import VLMClient
from ..services.vision_client import VisionClient

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "artifacts/phase4a_live"
BASE = ROOT / "artifacts/phase3_live/parallel.or71s67s"
MAX_ROUNDS = 5
PERCEPTION = "PERCEPTION_DRIFT"
PHYSICS = "PART_PHYSICAL_ERROR"
LOGIC = "SCRIPT_LOGIC_ERROR"
BOUNDS = {
    PERCEPTION: {
        "contour_extra_px": (0, 5),
        "retry_contour": (False, True),
        "snap_support_px": (0.5, 2.0),
    },
    PHYSICS: {
        "hold_steps": (12, 60),
        "return_step_deg": (2.5, 5.0),
        "pour_step_deg": (0.75, 1.4),
        "pretilt_deg": (68, 78),
        "gap_delta_mm": (-5, 5),
        "retreat_delta_mm": (-5, 5),
        "lip_clearance_mm": (43, 65),
    },
    LOGIC: {
        "grasp_part": ("neck", "body", "handle"),
        "restore_step": ("open", "close", "lift", "hover", "return"),
    },
}


def validate_proposal(obj):
    if (
        type(obj) != dict
        or set(obj) != {"category", "patch"}
        or type(obj["category"]) != str
    ):
        raise ValueError("Require category and patch only")
    bounds = BOUNDS.get(obj["category"])
    patch = obj["patch"]
    if not bounds or type(patch) != dict or not 1 <= len(patch) <= 2:
        raise ValueError("Invalid attribution")
    for k, x in patch.items():
        if k not in bounds:
            raise ValueError("Disallowed slot")
        if k == "retry_contour":
            if type(x) != bool:
                raise ValueError("Expected boolean")
        elif obj["category"] == LOGIC:
            if type(x) != str or x not in bounds[k]:
                raise ValueError("Invalid script edit")
        elif type(x) not in (int, float) or not bounds[k][0] <= x <= bounds[k][1]:
            raise ValueError("Outside calibration limits")
        elif k in ("hold_steps", "contour_extra_px") and type(x) != int:
            raise ValueError("Expected integer")
    return obj


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def local():
    endpoint = f"/tmp/anchor-rua-vision-{os.getuid()}/vision.sock"
    client = VisionClient(os.getenv("ANCHOR_SOCKET", endpoint), timeout=300)
    h = client.request("/health")
    if not h.get("semantic") or h["device"] != "cuda":
        raise RuntimeError("Local GPU service unavailable")
    return VLMClient("local", vision=client)


def return_cost(cfg, angle_step):
    """Nominal number of joint commands for a roll-dominated reverse stroke."""
    import math

    strokes = (
        cfg["max_deg"] - cfg["pretilt_deg"],
        cfg["pretilt_deg"] - cfg["upright_deg"],
    )

    def cost(angle):
        n = math.ceil(angle / angle_step)
        return n * math.ceil(math.radians(angle / n) / 0.06)

    return sum(map(cost, strokes))


def proposals(current, fault="", stage=""):
    # Search a bounded grid, never relax the triangulation or width safety gates.
    patches = {
        PERCEPTION: [dict(contour_extra_px=n) for n in (2, 3, 4, 5)],
        PHYSICS: [
            dict(hold_steps=h, return_step_deg=d)
            for h, d in ((24, 4.0), (20, 3.25), (16, 3.25), (14, 5.0))
        ]
        + [dict(gap_delta_mm=-3), dict(retreat_delta_mm=2), dict(pour_step_deg=0.9)],
        LOGIC: [dict(grasp_part="neck")]
        + [dict(restore_step=k) for k in BOUNDS[LOGIC]["restore_step"]],
    }
    if stage == "return" and current["hold_steps"] <= 24:
        # Another timeout: enumerate only proposals that save actions with joint limits.
        now = return_cost(current, current["return_step_deg"]) + current["hold_steps"]
        savings = [
            dict(hold_steps=h, return_step_deg=s)
            for h in (16, 14, 12)
            for s in (3.25, 3.4)
            if return_cost(current, s) + h <= now - 6
        ]
        if savings:
            patches[PHYSICS] = savings
    if stage == "lower":
        # Only clearance *before* local retraction affects this stroke.
        speeds = [
            s
            for s in (3.0, 3.25, 3.4, 4.0, 4.5)
            if return_cost(current, s)
            <= return_cost(current, current["return_step_deg"]) - 10
        ]
        patches[PHYSICS] = [
            dict(lip_clearance_mm=n, return_step_deg=s)
            if s
            else dict(lip_clearance_mm=n)
            for n in (50, 55, 60, 65)
            if n > current["lip_clearance_mm"]
            for s in (speeds or [None])
        ]
    if "anchor domain" in fault:
        patches[PERCEPTION] = [dict(snap_support_px=r) for r in (1.0, 1.5, 2.0)]
    if "reprojection error" in fault:
        # A rejected initial pair precedes any boundary-band search.
        patches[PERCEPTION] = [dict(retry_contour=True)]
    return [
        validate_proposal(dict(category=c, patch=p))
        for c, opts in patches.items()
        for p in opts
        if any(current.get(k) != v for k, v in p.items())
    ]


def propose(source, out, current, seeds=range(1, 6)):
    out.mkdir(parents=True, exist_ok=True)
    vlm = local()
    records = []
    for seed in seeds:
        folder = source / f"seed_{seed}"
        r = read(folder / "report.json")
        if r["task_success"]:
            continue
        path = out / f"failure_{seed}.png"
        if (folder / "failure.png").exists():
            path.write_bytes((folder / "failure.png").read_bytes())
            img = cv2.imread(str(path))
            rejected = r.get("survey_attempts", [{}])[-1].get("reason")
            if r.get("stage") == "survey" and rejected:
                cv2.rectangle(img, (0, 22), (img.shape[1], 46), (28, 25, 22), -1)
                cv2.putText(
                    img,
                    "Rejected pair: " + rejected[:62],
                    (8, 39),
                    0,
                    0.45,
                    (80, 185, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imwrite(str(path), img)
            rgb = img[:, :, ::-1].copy()
        else:
            rgb = archived_failure(folder, r, path)
        end = r["evaluation"]["end"]
        facts = dict(
            stage=r.get("stage", "return" if r.get("steps") else "survey"),
            step=r["actions"],
            timeout=r["actions"] >= 400,
            fault=r.get("error", "").strip().split("\n")[-1][:140],
            inside=end["inside_ratio"],
            residual=end["residual_ratio"],
        )
        facts["fault"] = facts["fault"].split(", goal=")[0]
        choices = proposals(current, facts["fault"], facts["stage"])
        if facts["stage"] == "lower":
            facts["reverse_action_estimates"] = {
                str(s): return_cost(current, s)
                for s in (3.0, 3.25, 3.4, current["return_step_deg"])
            }
        prompt = (
            "Inspect the RGB overlay and classify the primary failure. Select ONE exact JSON proposal. "
            "PERCEPTION_DRIFT for stereo/contour support errors: retry_contour for a rejected initial pair, widen the band for a missing edge. "
            "For empty anchor domain use the smallest feasible snap_support_px within the original mask. "
            "PART_PHYSICAL_ERROR for motion timing/clearance: if good transfer but timeout on return, "
            "save at least 25 actions by reducing dwell and increasing return angle step. "
            "For tracking errors during descent, increase pre-retraction lip clearance and minimize reverse action cost under the joint speed limit. "
            "SCRIPT_LOGIC_ERROR only for a missing action or incorrect role. "
            "No coordinates or explanations. Observations "
            + json.dumps(facts)
            + " Options "
            + json.dumps(choices, separators=(",", ":"))
        )
        proposal = validate_proposal(vlm.semantic(prompt, rgb=rgb, choices=choices))
        if proposal not in choices:
            raise ValueError("Out-of-grid proposal")
        entry = dict(
            seed=seed,
            evidence=facts,
            overlay=path.name,
            proposal=proposal,
            response=vlm.last,
        )
        print(entry, flush=True)
        records.append(entry)
        save(out / "attribution.json", dict(rows=records, calls=vlm.calls))
    return records


def baseline():
    from ..tasks.pour_motion import Settings, pour
    import inspect

    settings = asdict(Settings())
    settings.pop("snap_support_px")
    settings.pop("retry_contour")  # absent in the archived Phase 3 configuration
    return dict(settings=settings, script=inspect.getsource(pour))


def operations(script):
    """Reject arbitrary code, nested calls, non-string arguments and new operations."""
    import ast

    if len(script.splitlines()) > 20:
        raise ValueError("Script limit")
    tree = ast.parse(script)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected a single semantic script")
    fn = tree.body[0]
    if fn.decorator_list or script.splitlines()[0] != "def pour(p):":
        raise ValueError("Invalid header")
    result = []
    for stmt in fn.body:
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            raise ValueError("Expected primitive")
        node = stmt.value
        if not (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "p"
            and node.func.attr in ("frame", "align", "drive", "grip")
            and not node.keywords
            and all(
                isinstance(n, ast.Constant) and type(n.value) == str for n in node.args
            )
        ):
            raise ValueError("Invalid primitive")
        result.append((node.func.attr, tuple(n.value for n in node.args)))
    return result


def run_script(script, state):
    calls = operations(script)
    canonical = operations(baseline()["script"])
    if calls[1:] != canonical[1:] or calls[0] not in [
        ("frame", ("bottle", k)) for k in BOUNDS[LOGIC]["grasp_part"]
    ]:
        raise ValueError("Unqualified primitive sequence")
    for method, args in calls:
        if state.adapter.ended:
            break
        getattr(state, method)(*args)


def candidate(old, records):
    import copy

    new = copy.deepcopy(old)
    for row in records:
        item = validate_proposal(row["proposal"])
        if item["category"] != LOGIC:
            new["settings"].update(item["patch"])
            continue
        lines = new["script"].splitlines()
        for k, v in item["patch"].items():
            if k == "grasp_part":
                lines[1] = f'    p.frame("bottle", "{v}")'
            else:
                template = baseline()["script"].splitlines()
                idx = next(
                    i
                    for i, line in enumerate(template)
                    if f'"{v}"' in line or (v == "hover" and '"receiver"' in line)
                )
                if template[idx] not in lines:
                    lines.insert(idx, template[idx])
        new["script"] = "\n".join(lines) + "\n"
        operations(new["script"])
    return new


def gate(old, rows, config):
    operations(config["script"])
    if (
        {r["seed"] for r in rows} != set(range(1, 6))
        or len(rows) != 5
        or len({r["gpu"] for r in rows}) != 5
    ):
        raise ValueError("Five isolated qualification workers required")
    if any(
        r["gpu"] == 0
        or r["exit_code"]
        or sum(r["vlm"].values())
        or r["steps"] > 400
        or r["metrics"]["task_success"] != r["task_success"]
        for r in rows
    ):
        raise ValueError("Invalid native evaluation")

    def score(data):
        passed = [r for r in data if r["task_success"]]
        steps = [r["steps"] for r in passed]
        return dict(
            success=len(passed),
            mean_steps=float(np.mean(steps)) if steps else None,
            min_margin=400 - max(steps) if steps else None,
        )

    a, b = score(old), score(rows)
    ok = b["success"] > a["success"] or (
        b["success"] == a["success"]
        and b["success"] > 0
        and b["mean_steps"] <= a["mean_steps"] - 10
        and b["min_margin"] >= a["min_margin"]
    )
    return dict(
        before=a, after=b, accepted=ok, lines=len(config["script"].splitlines())
    )


def initial_rows():
    rows = []
    for i in range(6):
        r = read(BASE / f"seed_{i}/report.json")
        rows.append(
            dict(
                seed=i,
                task_success=r["task_success"],
                steps=r["actions"],
                metrics=r["evaluation"]["end"],
                vlm=r["vlm_calls"],
            )
        )
    return rows


def evolve(limit=5):
    from ..tests.phase4a_batch import batch

    if not 1 <= limit <= MAX_ROUNDS:
        raise ValueError("Budget is 1 to 5")
    LIVE.mkdir(exist_ok=True)
    old = initial_rows()[1:]
    trial = old
    promoted = False
    config = baseline()
    source = BASE
    for i in range(1, limit + 1):
        path = LIVE / f"round_{i}"
        path.mkdir(exist_ok=True)
        attr = path / "attribution.json"
        records = (
            read(attr)["rows"]
            if attr.exists()
            else propose(source, path, config["settings"])
        )
        if {r["seed"] for r in records} != {
            r["seed"] for r in trial if not r["task_success"]
        }:
            raise RuntimeError("Incomplete attribution")
        new = candidate(config, records)
        save(path / "candidate.json", new)
        rows = (
            read(path / "batch.json")["rows"]
            if (path / "batch.json").exists()
            else batch(path, [(f"seed_{k}", "gate", k) for k in range(1, 6)], new)
        )
        decision = gate(old, rows, new)
        save(path / "gate.json", decision)
        print("GATE", decision, flush=True)
        # Explore from the last experiment even when rejected. Only a promoted
        # incumbent is used for qualification and can become the deployment bundle.
        config, trial, source = new, rows, path
        if decision["accepted"]:
            old, promoted = rows, True
            save(LIVE / "qualified.json", dict(round=i, config=config, gate=decision))
        if decision["after"]["success"] == 5 and decision["accepted"]:
            break
    if not promoted:
        raise RuntimeError("No qualified candidate")
    winner = read(LIVE / "qualified.json")
    save(LIVE / "frozen.json", winner)
    return winner["config"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    evolve(parser.parse_args().rounds)
