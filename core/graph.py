"""Lightweight pure-Python Graph-as-Policy executor with zero external dependencies."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

DONE = "__done__"
ABORT = "__abort__"
TERMINALS = (DONE, ABORT)
STATUSES = ("ok", "fail", "retry")
NodeStatus = Literal["ok", "fail", "retry"]


@dataclass(frozen=True)
class NodeResult:
    """Return contract for every graph node function."""

    status: NodeStatus
    next_node: str | None = None
    cause: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"Invalid NodeResult status {self.status!r}; expected one of {STATUSES}")


@dataclass
class GraphContext:
    """Runtime context visible to policy nodes (strictly free of harness/privileged handles)."""

    robot: Any
    params: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    step_budget: int | None = None

    def step_index(self) -> int:
        return int(getattr(self.robot, "step_count", 0))

    def remaining_steps(self) -> int | None:
        if self.step_budget is None:
            return None
        return max(0, int(self.step_budget) - self.step_index())


@dataclass(frozen=True)
class NodeSpec:
    """Declarative specification for one node in a directed policy graph."""

    node_id: str
    fn: Callable[[GraphContext], NodeResult]
    transitions: dict[str, str] = field(default_factory=dict)
    condition: Callable[[GraphContext, NodeResult], str] | None = None
    max_visits: int = 3
    on_error: str | None = None


@dataclass(frozen=True)
class Graph:
    """Declarative directed policy graph with bounded retries and hard transition/step limits."""

    name: str
    start: str
    nodes: dict[str, NodeSpec]
    max_transitions: int = 64
    step_budget: int | None = None

    def validate(self) -> "Graph":
        if self.start not in self.nodes:
            raise ValueError(f"Start node {self.start!r} missing from graph {self.name!r}")
        if self.max_transitions < 1:
            raise ValueError("max_transitions must be >= 1")
        valid_targets = set(self.nodes) | set(TERMINALS)
        for nid, spec in self.nodes.items():
            if spec.node_id != nid:
                raise ValueError(f"Node key {nid!r} disagrees with spec.node_id {spec.node_id!r}")
            if spec.max_visits < 1:
                raise ValueError(f"Node {nid!r} max_visits must be >= 1")
            for status, target in spec.transitions.items():
                if status not in STATUSES:
                    raise ValueError(f"Node {nid!r} has invalid transition status {status!r}")
                if target not in valid_targets:
                    raise ValueError(f"Node {nid!r} transition {status!r} -> unknown target {target!r}")
            if spec.on_error is not None and spec.on_error not in valid_targets:
                raise ValueError(f"Node {nid!r} on_error -> unknown target {spec.on_error!r}")
        return self


@dataclass(frozen=True)
class GraphHooks:
    """Outer harness lifecycle hooks invisible to node functions."""

    on_node_enter: Callable[[str, int], None] | None = None
    on_node_exit: Callable[[str, NodeResult, int], None] | None = None


class GraphExecutor:
    """Execute a validated Graph with bounded visits, error routing, and lifecycle hooks."""

    def __init__(
        self,
        graph: Graph,
        *,
        hooks: GraphHooks | None = None,
        on_node_enter: Callable[[str, int], None] | None = None,
        on_node_exit: Callable[[str, NodeResult, int], None] | None = None,
    ) -> None:
        self.graph = graph.validate()
        self._on_enter = on_node_enter or (hooks.on_node_enter if hooks else None)
        self._on_exit = on_node_exit or (hooks.on_node_exit if hooks else None)
        self.trace: list[dict[str, Any]] = []

    def _resolve_next(self, spec: NodeSpec, ctx: GraphContext, result: NodeResult, *, raised: bool) -> str:
        valid = set(self.graph.nodes) | set(TERMINALS)
        if raised and spec.on_error is not None:
            return spec.on_error
        if result.next_node is not None:
            if result.next_node not in valid:
                raise ValueError(f"Node {spec.node_id!r} returned unknown next_node {result.next_node!r}")
            return result.next_node
        if spec.condition is not None:
            target = spec.condition(ctx, result)
            if target not in valid:
                raise ValueError(f"Node {spec.node_id!r} condition returned unknown target {target!r}")
            return target
        if result.status in spec.transitions:
            return spec.transitions[result.status]
        if result.status == "retry":
            return spec.node_id
        if result.status == "fail" and spec.on_error is not None:
            return spec.on_error
        return ABORT

    def run(self, ctx: GraphContext) -> dict[str, Any]:
        self.trace = []
        visits: dict[str, int] = {}
        cur = self.graph.start
        transitions = 0
        budget = ctx.step_budget if ctx.step_budget is not None else self.graph.step_budget
        terminal = ABORT
        termination_reason = "completed"

        while True:
            if cur in TERMINALS:
                terminal = cur
                termination_reason = "done" if cur == DONE else (termination_reason if termination_reason != "completed" else "aborted")
                break
            if bool(getattr(ctx.robot, "ended", False)):
                terminal, termination_reason = ABORT, "env_ended"
                break
            if budget is not None and ctx.step_index() >= int(budget):
                terminal, termination_reason = ABORT, "step_budget_exhausted"
                break
            if transitions >= self.graph.max_transitions:
                terminal, termination_reason = ABORT, "max_transitions_exceeded"
                break

            spec = self.graph.nodes[cur]
            if visits.get(cur, 0) >= spec.max_visits:
                if spec.on_error is not None and spec.on_error != cur:
                    termination_reason = f"max_visits:{cur}"
                    cur = spec.on_error
                    continue
                terminal, termination_reason = ABORT, f"max_visits:{cur}"
                break

            visits[cur] = visits.get(cur, 0) + 1
            transitions += 1
            enter_step = ctx.step_index()
            t0 = time.time()
            if self._on_enter is not None:
                self._on_enter(cur, enter_step)

            raised = False
            try:
                result = spec.fn(ctx)
                if not isinstance(result, NodeResult):
                    raise TypeError(f"Node {cur!r} returned {type(result).__name__}, expected NodeResult")
            except Exception as exc:
                raised = True
                result = NodeResult(status="fail", cause=f"exception:{type(exc).__name__}: {exc}")

            exit_step = ctx.step_index()
            t1 = time.time()
            if self._on_exit is not None:
                self._on_exit(cur, result, exit_step)

            self.trace.append(
                {
                    "node_id": cur,
                    "visit": visits[cur],
                    "status": result.status,
                    "cause": result.cause,
                    "metrics": dict(result.metrics),
                    "enter_step": enter_step,
                    "exit_step": exit_step,
                    "sim_steps": max(0, exit_step - enter_step),
                    "started_at": round(t0, 4),
                    "finished_at": round(t1, 4),
                    "duration_ms": round((t1 - t0) * 1000.0, 2),
                }
            )
            if result.status == "fail" and result.cause:
                termination_reason = f"{cur}:{result.cause}"
            cur = self._resolve_next(spec, ctx, result, raised=raised)

        return {
            "graph": self.graph.name,
            "terminal": terminal,
            "ok": terminal == DONE,
            "termination_reason": termination_reason,
            "transitions": transitions,
            "sim_steps": ctx.step_index(),
            "trace": list(self.trace),
        }


__all__ = [
    "ABORT",
    "DONE",
    "Graph",
    "GraphContext",
    "GraphExecutor",
    "GraphHooks",
    "NodeResult",
    "NodeSpec",
    "NodeStatus",
    "STATUSES",
    "TERMINALS",
]
