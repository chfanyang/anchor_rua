"""Paired validation zero-regression gate for manipulation and perception tracks.

Ported from PyRUA-Lean@origin/RSIJudge (evolve/gate.py) and extended for dual-track gating:
  - manipulation track: paired (task, seed) native success rate, stages, score; zero regression.
  - perception track: paired (task, seed) lower-is-better Chamfer / part pos & angle errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class IncompleteComparison(ValueError):
    """Raised when parent and candidate were not evaluated on identical valid paired cells."""


def _mean(values: Sequence[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _pair_cells(
    parent: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, int, int], Mapping[str, Any]], dict[tuple[str, int, int], Mapping[str, Any]]]:
    if not parent or not candidate:
        raise IncompleteComparison("empty comparison")
    for side, rows in (("parent", parent), ("candidate", candidate)):
        infra = [r for r in rows if r.get("infra_error") or r.get("kind") == "infra"]
        if infra:
            raise IncompleteComparison(f"{side} contains infrastructure failure(s)")

    def _index(rows: Sequence[Mapping[str, Any]], side: str) -> dict[tuple[str, int, int], Mapping[str, Any]]:
        indexed: dict[tuple[str, int, int], Mapping[str, Any]] = {}
        for row in rows:
            if "task" not in row or "seed" not in row:
                raise IncompleteComparison(f"{side} row missing 'task' or 'seed'")
            key = (str(row["task"]), int(row["seed"]), int(row.get("repeat", 0)))
            if key in indexed:
                raise IncompleteComparison(f"{side} duplicate cell {key}")
            indexed[key] = row
        return indexed

    p_map = _index(parent, "parent")
    c_map = _index(candidate, "candidate")
    if set(p_map) != set(c_map):
        only_p = sorted(set(p_map) - set(c_map))
        only_c = sorted(set(c_map) - set(p_map))
        raise IncompleteComparison(f"paired cells differ: parent_only={only_p}, candidate_only={only_c}")
    return p_map, c_map


def compare_manipulation(
    parent: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    zero_seed_regression: bool = True,
) -> dict[str, Any]:
    """Paired zero-regression gate for manipulation policies (higher success/stages/score wins)."""
    p_map, c_map = _pair_cells(parent, candidate)
    tasks = sorted({cell[0] for cell in p_map})
    per_task: dict[str, Any] = {}
    all_regressed_seeds: list[dict[str, Any]] = []
    all_improved_seeds: list[dict[str, Any]] = []

    for task in tasks:
        cells = sorted(cell for cell in p_map if cell[0] == task)
        p_rows = [p_map[c] for c in cells]
        c_rows = [c_map[c] for c in cells]

        def _metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
            stages = [float(r["stages_passed"]) for r in rows if r.get("stages_passed") is not None]
            scores = [float(r["score"]) for r in rows if r.get("score") is not None]
            return {
                "episodes": len(rows),
                "successes": sum(1 for r in rows if bool(r.get("success"))),
                "success_rate": round(sum(1 for r in rows if bool(r.get("success"))) / len(rows), 4),
                "mean_stages": round(_mean(stages), 4) if len(stages) == len(rows) else None,
                "mean_score": round(_mean(scores), 4) if len(scores) == len(rows) else None,
            }

        pm, cm = _metrics(p_rows), _metrics(c_rows)
        regressed = [c[1] for c in cells if bool(p_map[c].get("success")) and not bool(c_map[c].get("success"))]
        improved = [c[1] for c in cells if not bool(p_map[c].get("success")) and bool(c_map[c].get("success"))]
        for s in regressed:
            all_regressed_seeds.append({"task": task, "seed": s})
        for s in improved:
            all_improved_seeds.append({"task": task, "seed": s})

        sign, decided_by = 0, "tie"
        if cm["successes"] != pm["successes"]:
            sign = 1 if cm["successes"] > pm["successes"] else -1
            decided_by = "successes"
        else:
            for key in ("mean_stages", "mean_score"):
                pv, cv = pm[key], cm[key]
                if pv is not None and cv is not None and abs(cv - pv) > 1e-9:
                    sign = 1 if cv > pv else -1
                    decided_by = key
                    break

        per_task[task] = {
            "parent": pm,
            "candidate": cm,
            "result": sign,
            "decided_by": decided_by,
            "regressed_seeds": regressed,
            "improved_seeds": improved,
        }

    wins = [t for t, r in per_task.items() if r["result"] > 0]
    losses = [t for t, r in per_task.items() if r["result"] < 0]
    seed_blocked = bool(zero_seed_regression and all_regressed_seeds)
    accepted = bool(wins) and not losses and not seed_blocked

    if losses:
        reason = f"regresses on task(s): {', '.join(losses)}"
    elif seed_blocked:
        reason = f"seed regression on {all_regressed_seeds}"
    elif wins:
        reason = f"improved on {', '.join(wins)} with zero regression"
    else:
        reason = "tie on every task: parent kept"

    return {
        "track": "manipulation",
        "accepted": accepted,
        "reason": reason,
        "per_task": per_task,
        "regressed_seeds": all_regressed_seeds,
        "improved_seeds": all_improved_seeds,
    }


def compare_perception(
    parent: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    error_tol: float = 1e-4,
) -> dict[str, Any]:
    """Paired zero-regression gate for perception track (lower Chamfer/part error, non-decreasing valid_rate)."""
    p_map, c_map = _pair_cells(parent, candidate)
    tasks = sorted({cell[0] for cell in p_map})
    per_task: dict[str, Any] = {}

    for task in tasks:
        cells = sorted(cell for cell in p_map if cell[0] == task)
        p_rows, c_rows = [p_map[c] for c in cells], [c_map[c] for c in cells]

        def _pmetrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
            def _opt(key: str) -> float | None:
                vals = [float(r[key]) for r in rows if r.get(key) is not None]
                return round(_mean(vals), 5) if len(vals) == len(rows) else None

            valids = [float(bool(r.get("valid", True))) for r in rows]
            return {
                "samples": len(rows),
                "valid_rate": round(sum(valids) / len(valids), 4),
                "chamfer_mm": _opt("chamfer_mm"),
                "part_pos_err_mm": _opt("part_pos_err_mm"),
                "part_ang_err_deg": _opt("part_ang_err_deg"),
            }

        pm, cm = _pmetrics(p_rows), _pmetrics(c_rows)
        sign, decided_by = 0, "tie"
        if cm["valid_rate"] < pm["valid_rate"] - 1e-9:
            sign, decided_by = -1, "valid_rate_regression"
        elif cm["valid_rate"] > pm["valid_rate"] + 1e-9:
            sign, decided_by = 1, "valid_rate"
        else:
            for key in ("chamfer_mm", "part_pos_err_mm", "part_ang_err_deg"):
                pv, cv = pm[key], cm[key]
                if pv is not None and cv is not None:
                    if cv > pv + error_tol:
                        sign, decided_by = -1, f"{key}_regression"
                        break
                    if cv < pv - error_tol and sign == 0:
                        sign, decided_by = 1, key

        per_task[task] = {"parent": pm, "candidate": cm, "result": sign, "decided_by": decided_by}

    wins = [t for t, r in per_task.items() if r["result"] > 0]
    losses = [t for t, r in per_task.items() if r["result"] < 0]
    accepted = bool(wins) and not losses
    if losses:
        reason = f"perception regresses on {', '.join(losses)}"
    elif wins:
        reason = f"perception improved on {', '.join(wins)} with zero regression"
    else:
        reason = "perception tie on every task: parent kept"

    return {
        "track": "perception",
        "accepted": accepted,
        "reason": reason,
        "per_task": per_task,
    }
