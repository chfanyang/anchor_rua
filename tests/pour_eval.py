"""Read native scalar counts for offline reporting. No controller imports or feedback."""

import sys
from contextlib import contextmanager
from unittest.mock import patch


class PourEvaluation:
    def __init__(self, env):
        self.env = env
        manager = env.reward_manager
        self.check = manager.func_parser.is_A_fluid_in_B
        _, checks, mode, _ = manager.trigger_check_list[0][0]
        ((name, args),) = checks
        if name != "is_A_fluid_in_B" or mode != "rising_edge":
            raise ValueError("Expected the native rising-edge liquid evaluator")
        self.args = dict(args, env_idx=0)
        self.edges = []

    def _measure(self, args, rows):
        # The native function returns a single bool-like float. Observe only
        # scalar counters on return, including the zero-poured early exit.
        code = self.check.__func__.__code__

        def observe(frame, event, value):
            if frame.f_code is code and event == "return":
                values = frame.f_locals
                row = dict(step=int(self.env.take_action_cnt[0]), predicate=bool(value))
                for key in (
                    "total_count",
                    "ignored_count",
                    "effective_total",
                    "inside_count",
                    "residual_count",
                    "poured_count",
                ):
                    row[key] = int(values[key]) if key in values else None
                rows.append(row)

        previous = sys.getprofile()
        sys.setprofile(observe)
        try:
            return self.check(args)
        finally:
            sys.setprofile(previous)

    @contextmanager
    def listen(self):
        def counted(args):
            return self._measure(args, self.edges)

        # Instance-local forwarding tap. All decisions and results stay native.
        with patch.object(self.env.reward_manager.func_parser, "is_A_fluid_in_B", counted):
            yield

    def finish(self):
        # Only run after the last motion. Re-evaluate the pure predicate without
        # advancing the environment or changing any native trigger state.
        last = []
        self._measure(self.args, last)
        end = last[0]
        success = bool(self.env.end_flag[0] and self.env.success[0])
        for row in [*self.edges, end]:
            row["task_success"] = success and row["step"] == end["step"]
            for key, numerator, denominator in (
                ("inside_ratio", "inside_count", "poured_count"),
                ("residual_ratio", "residual_count", "effective_total"),
                ("ignored_ratio", "ignored_count", "total_count"),
            ):
                row[key] = row[numerator] / row[denominator] if row[denominator] else None
        return dict(
            rising_edges=self.edges,
            end=end,
            episode_ended=bool(self.env.end_flag[0]),
            step_limit=int(self.env.step_lim),
        )
