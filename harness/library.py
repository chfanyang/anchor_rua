"""Dual-track content-addressed immutable version library (perception & manipulation).

Ported from PyRUA-Lean@origin/RSIJudge (evolve/library.py) and ReSkill (candidates.py).
Enforces physical separation between perception track (Pi_perc) and manipulation track
(Pi_manip), SHA256 content-addressed revisions, read-only (0o444) freezing, and static
anti-cheat validation prior to freezing.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import stat
import time
from pathlib import Path
from typing import Any

TRACKS = ("perception", "manipulation")
_FORBIDDEN_MODULES = {
    "envs.oracle",
    "oracle",
    "harness",
    "pxr",
    "omni",
}
_FORBIDDEN_NAMES = {
    "scene_manager",
    "layout_manager",
    "reward_manager",
    "get_world_pose",
    "set_world_pose",
    "get_depth",
    "approximate_depth",
    "FluidObject",
    "ProhibitedArea",
}
_SKIP_PARTS = {"__pycache__", ".pytest_cache"}


class LibraryError(ValueError):
    """Raised when a library candidate or frozen revision violates integrity rules."""


def _collect_files(root: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise LibraryError(f"Symbolic link forbidden in library: {path}")
        if not path.is_file() or path.name == "manifest.json":
            continue
        if _SKIP_PARTS & set(path.relative_to(root).parts) or path.suffix in {".pyc", ".tmp"}:
            continue
        found[path.relative_to(root).as_posix()] = path.read_bytes()
    return found


def content_id(files: dict[str, bytes]) -> str:
    """Content-addressed 16-hex SHA256 identifier over file names and bytes."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(files[name]).digest())
    return digest.hexdigest()[:16]


def validate_tree(root: str | Path, *, allow_empty: bool = False) -> list[str]:
    """Statically validate all files in a candidate tree prior to freezing."""
    root = Path(root)
    if not root.is_dir():
        return [f"{root}: directory does not exist"]
    try:
        files = _collect_files(root)
    except LibraryError as exc:
        return [str(exc)]
    if not files:
        return [] if allow_empty else [f"{root}: empty candidate tree"]

    problems: list[str] = []
    for rel, raw in files.items():
        if not rel.endswith(".py"):
            continue
        try:
            text = raw.decode("utf-8")
            tree = ast.parse(text, filename=rel)
        except (UnicodeDecodeError, SyntaxError) as exc:
            problems.append(f"{rel}: parse error: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    if parts & _FORBIDDEN_MODULES or alias.name.startswith("envs.oracle"):
                        problems.append(f"{rel}:{node.lineno}: forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                if parts & _FORBIDDEN_MODULES or mod.startswith("envs.oracle"):
                    problems.append(f"{rel}:{node.lineno}: forbidden import from {mod!r}")
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
                problems.append(f"{rel}:{node.lineno}: forbidden name {node.id!r}")
            elif isinstance(node, ast.Attribute):
                if node.attr in _FORBIDDEN_NAMES:
                    problems.append(f"{rel}:{node.lineno}: forbidden attr {node.attr!r}")
                elif node.attr.startswith("_") and not (node.attr.startswith("__") and node.attr.endswith("__")):
                    problems.append(f"{rel}:{node.lineno}: forbidden private attr {node.attr!r}")
    return problems


class TrackLibrary:
    """Single immutable versioned track (either 'perception' or 'manipulation')."""

    def __init__(self, root: Path, track_name: str) -> None:
        if track_name not in TRACKS:
            raise LibraryError(f"Unknown track {track_name!r}; expected one of {TRACKS}")
        self.track_name = track_name
        self.root = Path(root).expanduser().resolve()

    @property
    def revisions_dir(self) -> Path:
        return self.root / "revisions"

    def active(self) -> str | None:
        path = self.root / "active.json"
        return json.loads(path.read_text(encoding="utf-8"))["revision"] if path.is_file() else None

    def manifest(self, revision: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{16}", revision):
            raise LibraryError(f"Invalid revision id: {revision!r}")
        return json.loads((self.revisions_dir / revision / "manifest.json").read_text(encoding="utf-8"))

    def revision_path(self, revision: str) -> Path:
        self.verify(revision)
        return self.revisions_dir / revision

    def freeze(self, source: str | Path, *, parent: str | None = None, note: str = "") -> str:
        """Freeze ``source`` into an immutable 0o444 revision with SHA256 manifest."""
        source = Path(source)
        problems = validate_tree(source, allow_empty=parent is None)
        if problems:
            raise LibraryError("; ".join(problems))
        files = _collect_files(source)
        rev = content_id(files)
        target = self.revisions_dir / rev
        if target.is_dir():
            self.verify(rev)
            return rev

        self.revisions_dir.mkdir(parents=True, exist_ok=True)
        staging = self.revisions_dir / f".{rev}.tmp-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for rel, data in files.items():
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)

        manifest = {
            "track": self.track_name,
            "revision": rev,
            "parent": parent,
            "note": note,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "files": {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted(files.items())},
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for path in staging.rglob("*"):
            if path.is_file():
                path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # 0o444
        staging.rename(target)
        return rev

    def verify(self, revision: str) -> dict[str, Any]:
        """Re-hash every file in a frozen revision and fail on any modification or extra file."""
        rev_dir = self.revisions_dir / revision
        if not rev_dir.is_dir():
            raise LibraryError(f"Revision not found: {self.track_name}/{revision}")
        manifest = self.manifest(revision)
        files = _collect_files(rev_dir)
        actual = {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted(files.items())}
        if actual != manifest["files"] or content_id(files) != revision:
            raise LibraryError(f"Frozen revision tampered: {self.track_name}/{revision}")
        return manifest

    def set_active(self, revision: str) -> None:
        self.verify(revision)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "active.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"track": self.track_name, "revision": revision}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def candidate(self, name: str, *, base: str | None = None) -> Path:
        """Create a writable candidate workspace cloned from ``base`` (default active)."""
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
            raise LibraryError(f"Invalid candidate name {name!r}")
        target = self.root / "candidates" / name
        if target.exists():
            raise LibraryError(f"Candidate already exists: {target}")
        base_rev = base or self.active()
        target.mkdir(parents=True)
        if base_rev is not None:
            self.verify(base_rev)
            for rel, data in _collect_files(self.revisions_dir / base_rev).items():
                dst = target / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
        return target

    def record_promotion(self, entry: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "track": self.track_name, **entry}
        with (self.root / "promotions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def promotions(self) -> list[dict[str, Any]]:
        path = self.root / "promotions.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def promote(
        self,
        candidate_dir: str | Path,
        *,
        gate_verdict: dict[str, Any],
        evidence: list[str] | None = None,
        note: str = "",
    ) -> str | None:
        """Freeze candidate; promote to active only if gate_verdict['accepted'] is True."""
        parent = self.active()
        rev = self.freeze(candidate_dir, parent=parent, note=note)
        accepted = bool(gate_verdict.get("accepted"))
        self.record_promotion(
            {
                "parent": parent,
                "candidate": rev,
                "accepted": accepted,
                "reason": gate_verdict.get("reason"),
                "per_task": gate_verdict.get("per_task"),
                "evidence": list(evidence or ()),
                "note": note,
            }
        )
        if accepted:
            self.set_active(rev)
            return rev
        return None

    def diff(self, old_rev: str | None, new_rev: str) -> dict[str, list[str]]:
        before = self.manifest(old_rev)["files"] if old_rev else {}
        after = self.manifest(new_rev)["files"]
        return {
            "added": sorted(set(after) - set(before)),
            "removed": sorted(set(before) - set(after)),
            "changed": sorted(k for k in set(after) & set(before) if after[k] != before[k]),
        }


class DualTrackLibrary:
    """Physically separated perception (Pi_perc) and manipulation (Pi_manip) version libraries."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.perception = TrackLibrary(self.root / "perception", "perception")
        self.manipulation = TrackLibrary(self.root / "manipulation", "manipulation")

    def track(self, name: str) -> TrackLibrary:
        if name == "perception":
            return self.perception
        if name == "manipulation":
            return self.manipulation
        raise LibraryError(f"Unknown track {name!r}; expected 'perception' or 'manipulation'")
