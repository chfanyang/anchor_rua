"""Static AST & regex anti-cheat gate for AnchorRUA architecture purity."""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIVILEGED_IDENTIFIERS = re.compile(
    r"\b("
    r"get_world_pose|set_world_pose|reward_manager|scene_manager|layout_manager|"
    r"is_A_fluid_in_B|func_parser|setprofile|pointcloud|point_cloud|"
    r"get_depth|depth_map|depth_image|approximate_depth|semantic_seg|instance_seg|"
    r"UsdGeom|bounding_box_3d|gt_pose|ground_truth_pose"
    r")\b"
)

CORE_TASK_HARDCODE = re.compile(
    r"\b("
    r"bottle|cup|mug|bowl|pour|pouring|liquid|wine|water|gold|"
    r"mouth_center|min_chroma|upper_component|standoff_widths|retreat_widths|"
    r"support_uv|COLOR_RGB2HSV|COLOR_BGR2HSV"
    r")\b",
    re.IGNORECASE,
)

CORE_COLOR_THRESHOLD = re.compile(
    r"\b(hsv|cvtColor\s*\([^)]*HSV)\b|(?:r\s*-\s*b|g\s*-\s*b|blue\s*-\s*red|green\s*-\s*red)\s*[<>]",
    re.IGNORECASE,
)

ALLOWED_EXECUTOR_METHODS = {
    "frame",
    "align",
    "drive",
    "grip",
    "clear_margin_of",
    "width_margin_of",
    "current",
}


class AntiCheatGateTests(unittest.TestCase):
    def test_no_privileged_sim_or_depth_in_runtime_packages(self):
        violations = []
        for pkg in ("core", "services", "agent", "tasks"):
            for path in sorted((ROOT / pkg).glob("*.py")):
                text = path.read_text(encoding="utf-8")
                for lineno, line in enumerate(text.splitlines(), 1):
                    if PRIVILEGED_IDENTIFIERS.search(line):
                        violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
                tree = ast.parse(text, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        if node.value.lower() in {
                            "depth",
                            "approximate_depth",
                            "pointcloud",
                            "point_cloud",
                            "semantic_segmentation",
                            "instance_segmentation",
                        }:
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno}: forbidden string {node.value!r}"
                            )
        self.assertEqual(violations, [], "Privileged simulator/depth access detected:\n" + "\n".join(violations))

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
            name for name in py_files if name.endswith(("_binding.py", "_motion.py", "_wrapper.py", "_helper.py"))
        ]
        self.assertEqual(forbidden_wrappers, [], f"Hidden task wrapper modules found: {forbidden_wrappers}")
        self.assertFalse((tasks_dir / "pour_binding.py").exists())
        self.assertFalse((tasks_dir / "pour_motion.py").exists())

        script = tasks_dir / "pour_liquid_into_cup.py"
        text = script.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(script))

        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(len(funcs), 1, "Expected exactly one top-level task function")
        fn = funcs[0]
        fn_lines = fn.end_lineno - fn.lineno + 1
        self.assertLessEqual(fn_lines, 20, f"Task function has {fn_lines} lines (> 20)")

        # Check imports: only stdlib math, numpy, and ..core.types.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name, {"math", "numpy"})
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.module, "core.types")

        # Every method invoked on the first parameter (executor) must be in the universal primitive API.
        ex_name = fn.args.args[0].arg
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == ex_name:
                    self.assertIn(
                        node.func.attr,
                        ALLOWED_EXECUTOR_METHODS,
                        f"Non-primitive executor call {ex_name}.{node.func.attr}",
                    )
                    # Ensure arm is never hardcoded to a string literal inside primitive calls.
                    for kw in node.keywords:
                        if kw.arg == "arm":
                            self.assertFalse(
                                isinstance(kw.value, ast.Constant),
                                f"Hardcoded arm={kw.value!r} at line {node.lineno}",
                            )


if __name__ == "__main__":
    unittest.main()
