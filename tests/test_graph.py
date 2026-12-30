"""CPU unit tests for pure-Python core/graph.py executor."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from ..core.graph import ABORT, DONE, Graph, GraphContext, GraphExecutor, GraphHooks, NodeResult, NodeSpec
from ..tasks import hang_mugs, pour_liquid_into_cup


class GraphExecutorTests(unittest.TestCase):
    def test_normal_flow_and_lifecycle_hooks(self):
        robot = SimpleNamespace(step_count=0, ended=False)
        events: list[tuple[str, str, int]] = []

        def n1(ctx: GraphContext) -> NodeResult:
            ctx.robot.step_count += 3
            ctx.state["x"] = 42
            return NodeResult("ok", metrics={"delta": 3})

        def n2(ctx: GraphContext) -> NodeResult:
            ctx.robot.step_count += 2
            return NodeResult("ok", metrics={"val": ctx.state["x"]})

        g = Graph(
            name="linear_test",
            start="n1",
            nodes={
                "n1": NodeSpec("n1", n1, {"ok": "n2"}),
                "n2": NodeSpec("n2", n2, {"ok": DONE}),
            },
        )
        hooks = GraphHooks(
            on_node_enter=lambda nid, s: events.append(("enter", nid, s)),
            on_node_exit=lambda nid, res, s: events.append(("exit", f"{nid}:{res.status}", s)),
        )
        out = GraphExecutor(g, hooks=hooks).run(GraphContext(robot=robot))
        self.assertTrue(out["ok"])
        self.assertEqual(out["terminal"], DONE)
        self.assertEqual(out["sim_steps"], 5)
        self.assertEqual(
            events,
            [("enter", "n1", 0), ("exit", "n1:ok", 3), ("enter", "n2", 3), ("exit", "n2:ok", 5)],
        )

    def test_bounded_retries_and_on_error_routing(self):
        robot = SimpleNamespace(step_count=0, ended=False)
        attempts = [0]

        def flaky(ctx: GraphContext) -> NodeResult:
            attempts[0] += 1
            ctx.robot.step_count += 1
            return NodeResult("retry", cause="transient_miss")

        def recover(ctx: GraphContext) -> NodeResult:
            ctx.state["recovered"] = True
            return NodeResult("ok")

        g = Graph(
            name="retry_test",
            start="flaky",
            nodes={
                "flaky": NodeSpec("flaky", flaky, {"ok": DONE, "retry": "flaky"}, max_visits=2, on_error="recover"),
                "recover": NodeSpec("recover", recover, {"ok": DONE}),
            },
        )
        ctx = GraphContext(robot=robot)
        out = GraphExecutor(g).run(ctx)
        self.assertEqual(attempts[0], 2)
        self.assertTrue(ctx.state.get("recovered"))
        self.assertEqual(out["terminal"], DONE)

    def test_exception_routes_to_on_error_and_step_budget_halts(self):
        robot = SimpleNamespace(step_count=0, ended=False)

        def boom(ctx: GraphContext) -> NodeResult:
            raise ValueError("simulated node crash")

        def cleanup(ctx: GraphContext) -> NodeResult:
            ctx.robot.step_count += 10
            return NodeResult("ok")

        def unreachable(ctx: GraphContext) -> NodeResult:
            ctx.state["should_not_run"] = True
            return NodeResult("ok")

        g = Graph(
            name="err_and_budget",
            start="boom",
            step_budget=5,
            nodes={
                "boom": NodeSpec("boom", boom, {"ok": "unreachable"}, on_error="cleanup"),
                "cleanup": NodeSpec("cleanup", cleanup, {"ok": "unreachable"}),
                "unreachable": NodeSpec("unreachable", unreachable, {"ok": DONE}),
            },
        )
        ctx = GraphContext(robot=robot)
        out = GraphExecutor(g).run(ctx)
        self.assertEqual(out["terminal"], ABORT)
        self.assertEqual(out["termination_reason"], "step_budget_exhausted")
        self.assertNotIn("should_not_run", ctx.state)
        self.assertIn("ValueError", out["trace"][0]["cause"])

    def test_baseline_task_graphs_validate(self):
        g_pour = pour_liquid_into_cup.build_graph().validate()
        g_hang = hang_mugs.build_graph().validate()
        self.assertEqual(g_pour.start, "perceive")
        self.assertEqual(g_hang.start, "perceive")
        self.assertEqual(len(g_pour.nodes), 5)
        self.assertEqual(len(g_hang.nodes), 5)


if __name__ == "__main__":
    unittest.main()
