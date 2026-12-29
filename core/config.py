"""Load AnchorRUA default configuration from configs/default.yaml."""

from pathlib import Path

import numpy as np
import yaml

from .part_memory import Archetype

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_config(path: Path | str | None = None) -> dict:
    target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config at {target}")
    return data


def table_plane_from_config(cfg: dict) -> tuple[np.ndarray, float]:
    tp = cfg["table_plane"]
    n = np.asarray(tp["normal"], dtype=float)
    n = n / np.linalg.norm(n)
    return n, -float(tp["z_m"])


def default_archetypes(cfg: dict | None = None) -> tuple[Archetype, ...]:
    cfg = cfg if cfg is not None else load_config()
    items = []
    for name, spec in cfg.get("archetypes", {}).items():
        items.append(
            Archetype(
                name=name,
                symmetry_type=spec.get("symmetry_type", "point"),
                needs_roll=bool(spec.get("needs_roll", False)),
                clear_margin_m=float(spec.get("clear_margin_m", 0.04)),
                width_margin_m=float(spec.get("width_margin_m", 0.015)),
            )
        )
    return tuple(items)


def resolve_archetype_name(part: str, cfg: dict | None = None, *, has_task_dir: bool = False) -> str:
    cfg = cfg if cfg is not None else load_config()
    mapping = cfg.get("part_archetypes", {})
    if part == "rim" and not has_task_dir:
        return "circular_opening"
    if part in mapping:
        return mapping[part]
    return "elongated_shaft"
