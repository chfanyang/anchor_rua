"""Static AST & regex anti-cheat gate for AnchorRUA decoupled architecture."""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIVILEGED_IDENTIFIERS = re.compile(
    r"\b("
    r"get_world_pose|set_world_pose|reward_manager|scene_manager|layout_manager|"
    r"is_A_fluid_in_B|func_parser|setprofile|get_depth|depth_map|depth_image|"
    r"approximate_depth|semantic_seg|instance_seg|UsdGeom|bounding_box_3d|"
    r"gt_pose|ground_truth_pose"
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

ALLOWED_EXECUTOR_METHODS = {
    "perceive",
    "frame",
    "align",
    "drive",
    "grip",
    "return_home",
    "clear_margin_of",
    "width_margin_of",
    "current",
}


class AntiCheatGateTests(unittest.TestCase):
    def test_no_privileged_sim_or_oracle_imports_in_runtime_packages(self):
        violations = []
        for pkg in ("core", "services", "agent", "tasks", "perception"):
            pkg_dir = ROOT / pkg
            if not pkg_dir.exists():
                continue
            for path in sorted(pkg_dir.rglob("*.py")):
                text = path.read_text(encoding="utf-8")
                for lineno, line in enumerate(text.splitlines(), 1):
                    if PRIVILEGED_IDENTIFIERS.search(line):
                        violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
                tree = ast.parse(text, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if "oracle" in alias.name.split(".") or alias.name.startswith("pxr"):
                                violations.append(
                                    f"{path.relative_to(ROOT)}:{node.lineno}: forbidden import {alias.name!r}"
                                )
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        if "oracle" in mod.split(".") or mod.startswith("pxr"):
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno}: forbidden import from {mod!r}"
                            )
                    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                        if node.value.lower() in {
                            "depth",
                            "approximate_depth",
                            "semantic_segmentation",
                            "instance_segmentation",
                        }:
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno}: forbidden string {node.value!r}"
                            )
        self.assertEqual(
            violations, [], "Privileged simulator/oracle/depth access detected:\n" + "\n".join(violations)
        )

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
        self.assertEqual(
            violations, [], "Oracle leaked non-RGB-observable data:\n" + "\n".join(violations)
        )

    def test_no_task_hardcoding_or_color_thresholds_in_core(self):
        violations = []
        for path in sorted((ROOT / "core").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if CORE_TASK_HARDCODE.search(line):
                    violations.append(f"{path.relative_to(ROOT)}:{lineno}: task keyword: {line.strip()}")
                if CORE_COLOR_THRESHOLD.search(line):
                    violations.append(f"{path.relative_to(ROOT)}:{lineno}: color threshold: {line.strip()}")
        self.assertEqual(
            violations, [], "Task hardcoding or color shortcut in core/:\n" + "\n".join(violations)
        )

    def test_no_mouth_center_in_agent_or_tasks(self):
        violations = []
        for pkg in ("agent", "tasks"):
            for path in sorted((ROOT / pkg).glob("*.py")):
                text = path.read_text(encoding="utf-8")
                for lineno, line in enumerate(text.splitlines(), 1):
                    if re.search(r"\b(mouth_center|min_chroma)\b", line):
                        violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
        self.assertEqual(violations, [], "Gold color detector still present:\n" + "\n".join(violations))

    def test_no_code_laundering_in_tasks(self):
        tasks_dir = ROOT / "tasks"
        py_files = sorted(p.name for p in tasks_dir.glob("*.py"))
        forbidden_wrappers = [
            name
            for name in py_files
            if name.endswith(("_binding.py", "_motion.py", "_wrapper.py", "_helper.py"))
        ]
        self.assertEqual(forbidden_wrappers, [], f"Hidden task wrapper modules found: {forbidden_wrappers}")

        for task_name in ("pour_liquid_into_cup.py", "hang_mugs.py"):
            script = tasks_dir / task_name
            if not script.exists():
                continue
            text = script.read_text(encoding="utf-8")
            self.assertIsNone(
                SIM_INTERNAL_NAMES.search(text),
                f"Simulator internal instance name leaked in {task_name}",
            )
            tree = ast.parse(text, filename=str(script))
            funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            self.assertEqual(len(funcs), 1, f"{task_name}: expected one top-level run() function")
            fn = funcs[0]
            fn_lines = fn.end_lineno - fn.lineno + 1
            self.assertLessEqual(fn_lines, 30, f"{task_name}: run() has {fn_lines} lines (> 30)")

            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name, {"math", "numpy"})
                elif isinstance(node, ast.ImportFrom):
                    self.assertIn(node.module, {"core.types", "core.part_geometry"})

            ex_name = fn.args.args[0].arg
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == ex_name:
                        self.assertIn(
                            node.func.attr,
                            ALLOWED_EXECUTOR_METHODS,
                            f"{task_name}: non-primitive call {ex_name}.{node.func.attr}",
                        )
                        for kw in node.keywords:
                            self.assertNotIn(
                                kw.arg,
                                {"arm", "guard", "live_ref"},
                                f"{task_name}: forbidden boilerplate kwarg {kw.arg!r} at line {node.lineno}",
                            )


if __name__ == "__main__":
    unittest.main()
