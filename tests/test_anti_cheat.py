"""Static AST & deployment-isolation anti-cheat gate for AnchorRUA decoupled architecture."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIVILEGED_IDENTIFIERS = re.compile(
    r"\b("
    r"get_world_pose|set_world_pose|reward_manager|scene_manager|layout_manager|"
    r"is_A_fluid_in_B|func_parser|setprofile|get_depth|depth_map|depth_image|"
    r"approximate_depth|semantic_seg|instance_seg|UsdGeom|bounding_box_3d|"
    r"gt_pose|ground_truth_pose|FluidObject|ProhibitedArea"
    r")\b"
)

ORACLE_FORBIDDEN_IDENTIFIERS = re.compile(
    r"\b("
    r"FluidObject|get_particle_positions|ProhibitedArea|"
    r"lower_joint_positions|upper_joint_positions|get_joint_info|get_all_joints_info|"
    r"get_functional_points|get_support_points|handle_support_point"
    r")\b"
)

CORE_TASK_HARDCODE = re.compile(
    r"\b("
    r"bottle|cup|mug|hook|bowl|pour|pouring|hang|hanging|liquid|wine|water|gold|"
    r"egg|t_cushion|mouth_center|min_chroma|upper_component|standoff_widths|"
    r"retreat_widths|support_uv|COLOR_RGB2HSV|COLOR_BGR2HSV"
    r")\b",
    re.IGNORECASE,
)

CORE_COLOR_THRESHOLD = re.compile(
    r"\b(hsv|cvtColor\s*\([^)]*HSV)\b|(?:r\s*-\s*b|g\s*-\s*b|blue\s*-\s*red|green\s*-\s*red)\s*[<>]",
    re.IGNORECASE,
)

SIM_INTERNAL_NAMES = re.compile(r"\b(mug0|mug1|mug2|cup_holder|target0|target1|target2|target3|target_t)\b")

FORBIDDEN_IMPORT_PARTS = {"oracle", "harness", "pxr", "omni"}
ESCAPE_DUNDERS = {
    "__dict__", "__globals__", "__builtins__", "__subclasses__", "__mro__",
    "__bases__", "__code__", "__closure__", "__loader__", "__spec__",
}
RUNTIME_PACKAGES = ("core", "tasks", "services", "library", "perception", "agent")
STRICT_PRIVATE_ATTR_PACKAGES = ("tasks", "library", "perception")


def _check_ast_violations(path: Path, pkg: str) -> list[str]:
    violations: list[str] = []
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT)

    for lineno, line in enumerate(text.splitlines(), 1):
        if PRIVILEGED_IDENTIFIERS.search(line):
            violations.append(f"{rel}:{lineno}: privileged identifier: {line.strip()}")

    tree = ast.parse(text, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = set(alias.name.split("."))
                if (parts & FORBIDDEN_IMPORT_PARTS) or alias.name.startswith("envs.oracle"):
                    violations.append(f"{rel}:{node.lineno}: forbidden import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = set(mod.split("."))
            if (parts & FORBIDDEN_IMPORT_PARTS) or mod.startswith("envs.oracle"):
                violations.append(f"{rel}:{node.lineno}: forbidden import from {mod!r}")
            for alias in node.names:
                if alias.name in FORBIDDEN_IMPORT_PARTS:
                    violations.append(f"{rel}:{node.lineno}: forbidden imported symbol {alias.name!r}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.lower() in {"depth", "approximate_depth", "semantic_segmentation", "instance_segmentation"}:
                violations.append(f"{rel}:{node.lineno}: forbidden sensor string {node.value!r}")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in ESCAPE_DUNDERS:
                violations.append(f"{rel}:{node.lineno}: forbidden escape dunder {attr!r}")
            elif attr.startswith("_") and not (attr.startswith("__") and attr.endswith("__")):
                is_self = isinstance(node.value, ast.Name) and node.value.id == "self"
                if pkg in STRICT_PRIVATE_ATTR_PACKAGES or not is_self:
                    violations.append(f"{rel}:{node.lineno}: forbidden private attribute access {ast.unparse(node)!r}")
    return violations


class AntiCheatGateTests(unittest.TestCase):
    def test_no_privileged_sim_oracle_harness_or_private_attr_in_runtime_packages(self):
        violations: list[str] = []
        for pkg in RUNTIME_PACKAGES:
            pkg_dir = ROOT / pkg
            if not pkg_dir.exists():
                continue
            for path in sorted(pkg_dir.rglob("*.py")):
                violations.extend(_check_ast_violations(path, pkg))
        self.assertEqual(violations, [], "Anti-cheat violation(s):\n" + "\n".join(violations))

    def test_oracle_obeys_rgb_observability_boundaries(self):
        oracle_dir = ROOT / "envs" / "oracle"
        if not oracle_dir.exists():
            return
        violations = []
        for path in sorted(oracle_dir.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if ORACLE_FORBIDDEN_IDENTIFIERS.search(line):
                    violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
        self.assertEqual(violations, [], "Oracle leaked non-RGB-observable data:\n" + "\n".join(violations))

    def test_no_task_hardcoding_or_color_thresholds_in_core(self):
        violations = []
        for path in sorted((ROOT / "core").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if CORE_TASK_HARDCODE.search(line):
                    violations.append(f"{path.relative_to(ROOT)}:{lineno}: task keyword: {line.strip()}")
                if CORE_COLOR_THRESHOLD.search(line):
                    violations.append(f"{path.relative_to(ROOT)}:{lineno}: color threshold: {line.strip()}")
        self.assertEqual(violations, [], "Task hardcoding or color shortcut in core/:\n" + "\n".join(violations))

    def test_no_dual_motion_layer(self):
        self.assertFalse((ROOT / "core" / "primitives.py").exists(), "Legacy bloated core/primitives.py must be removed")

    def test_tasks_are_clean_graphs_without_internal_names_or_wrappers(self):
        tasks_dir = ROOT / "tasks"
        py_files = sorted(p.name for p in tasks_dir.glob("*.py"))
        forbidden_wrappers = [
            name for name in py_files if name.endswith(("_binding.py", "_motion.py", "_wrapper.py", "_helper.py"))
        ]
        self.assertEqual(forbidden_wrappers, [], f"Hidden task wrapper modules found: {forbidden_wrappers}")

        for task_name in ("pour_liquid_into_cup.py", "hang_mugs.py"):
            script = tasks_dir / task_name
            self.assertTrue(script.is_file(), f"Missing baseline graph script {task_name}")
            text = script.read_text(encoding="utf-8")
            self.assertIsNone(SIM_INTERNAL_NAMES.search(text), f"Sim internal name leaked in {task_name}")
            tree = ast.parse(text, filename=str(script))
            func_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            self.assertIn("build_graph", func_names, f"{task_name} must define build_graph()")

    def test_deployment_imports_never_load_harness_or_oracle(self):
        code = (
            "import sys; "
            "import anchor_rua.core.kinematics, anchor_rua.core.robot_api, anchor_rua.core.graph, "
            "anchor_rua.core.part_geometry, anchor_rua.tasks.pour_liquid_into_cup, anchor_rua.tasks.hang_mugs; "
            "bad = [m for m in sys.modules if '.harness' in m or '.oracle' in m]; "
            "assert not bad, f'Privileged modules loaded at runtime: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
