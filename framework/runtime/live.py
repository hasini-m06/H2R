"""Live closed-loop controller. Ties one RobotAdapter + PolicyAdapter + TaskSpec and drives the loop.

Execution model (from policy_client.py:10): query the policy for a (horizon, action_dim) chunk, apply all
rows in order open-loop at the robot's control rate (G1: decimation 6 x dt 1/120 = 20 Hz), then query again
with the fresh observation. One ``step()`` == one chunk == one re-query, per the GR00T contract (8 rows @
20 Hz). Frames may come from the simulator or a live camera; this module imports no Isaac/torch.

Pacing: rows are applied on a ``perf_counter`` deadline schedule at ``rate_hz`` (defaults to the robot's
control rate). The deadline is re-anchored after each ``predict()`` so a slow policy query does not make the
loop fire a burst of rows back-to-back to "catch up" (a real-hardware safety issue, not just a stat).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from framework.models.base import PolicyAdapter
from framework.robots.base import RobotAdapter
from framework.runtime.types import ActionChunk, Observation
from framework.tasks.base import TaskSpec


@dataclass
class StepResult:
    """Timing and shape summary of one chunk step (also stored on ``LiveController.last_result``)."""

    index: int
    chunk_shape: tuple[int, int]
    predict_ms: float
    apply_ms: float
    rows_applied: int
    requeried: bool = True  # every step re-queries the policy (one chunk per step)

    @property
    def total_ms(self) -> float:
        return self.predict_ms + self.apply_ms


class LiveController:
    """Drives one robot with one policy on one task. Signatures match the architect's contract.

    ``step()`` returns the ActionChunk it applied (the contract); its timing is on ``self.last_result``.
    ``run()`` adds one optional ``on_step`` callback (for a viewer). Achieved row-rate and per-step predict
    latency are exposed on ``self`` after a run.
    """

    def __init__(self, robot: RobotAdapter, policy: PolicyAdapter, task: TaskSpec,
                 rate_hz: float | None = None, instruction_key: str = "sort"):
        self.robot = robot
        self.policy = policy
        self.task = task
        self.rate_hz = rate_hz if rate_hz is not None else robot.action_hz
        self.instruction_key = instruction_key
        self.last_result: StepResult | None = None
        self.succeeded: bool = False           # set True if the task success predicate fired during run()
        self.achieved_hz: float = 0.0          # rows applied per wall-clock second over the run
        self.avg_predict_ms: float = 0.0
        self._rows_total = 0
        self._run_seconds = 0.0

    def _instruction(self) -> str:
        instr = self.task.instructions
        return instr.get(self.instruction_key) or next(iter(instr.values()))

    def observe(self) -> Observation:
        """Build an Observation from the robot's current state + cameras + the task instruction."""
        return Observation(
            state=np.asarray(self.robot.read_state(), dtype=np.float32),
            frames=self.robot.read_cameras(),
            instruction=self._instruction(),
        )

    def step(self) -> ActionChunk:
        """Observe, predict one chunk, apply every row in order paced at ``rate_hz``; return the chunk."""
        t0 = time.perf_counter()
        chunk = self.policy.predict(self.observe())
        predict_ms = (time.perf_counter() - t0) * 1e3

        period = 1.0 / self.rate_hz if self.rate_hz > 0 else 0.0
        apply_t0 = time.perf_counter()
        next_t = apply_t0  # re-anchor after predict so we don't burst to catch up
        rows = np.asarray(chunk.actions, dtype=np.float32)
        for row in rows:
            self.robot.apply_action(row)
            next_t += period
            remaining = next_t - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
        apply_ms = (time.perf_counter() - apply_t0) * 1e3

        idx = (self.last_result.index + 1) if self.last_result else 0
        self.last_result = StepResult(
            index=idx, chunk_shape=(chunk.horizon, chunk.action_dim),
            predict_ms=predict_ms, apply_ms=apply_ms, rows_applied=int(rows.shape[0]),
        )
        return chunk

    def _check_success(self) -> bool:
        """Evaluate ``task.success`` from the robot's reported object positions. Raises if unsupported."""
        try:
            objs = self.robot.read_object_positions()
        except NotImplementedError as e:
            raise ValueError(f"stop_on_success needs robot.read_object_positions(): {e}") from e
        missing = [o.name for o in self.task.objects if o.name not in objs]
        if missing:
            raise ValueError(f"robot does not report object(s) the task needs: {missing}")
        pos = np.stack([np.asarray(objs[o.name], dtype=np.float32) for o in self.task.objects])
        zones = np.array([t.xy for t in self.task.targets], dtype=np.float32)
        return all(self.task.success(pos, zones))

    def run(self, max_chunks: int | None = None, on_step=None, stop_on_success: bool = False) -> None:
        """Reset, then repeat ``step()`` until ``max_chunks`` is reached (or Ctrl-C).

        ``on_step`` receives each ``StepResult``. If ``stop_on_success`` is True and the robot exposes
        ``read_object_positions()``, the task success predicate is evaluated at each chunk boundary and the
        loop stops (setting ``self.succeeded``) the moment every object is in place. ``stop_on_success`` is
        a fail-loud opt-in: if the robot cannot report object positions (or lacks one the task needs) it
        raises ValueError rather than silently never stopping.
        """
        self.robot.reset()
        self.policy.load()
        self.succeeded = False
        rows_total, predict_ms_total, n = 0, 0.0, 0
        t0 = time.perf_counter()
        try:
            while max_chunks is None or n < max_chunks:
                self.step()
                r = self.last_result
                rows_total += r.rows_applied
                predict_ms_total += r.predict_ms
                n += 1
                if on_step is not None:
                    on_step(r)
                if stop_on_success and self._check_success():
                    self.succeeded = True
                    break
        except KeyboardInterrupt:
            pass
        self._run_seconds = time.perf_counter() - t0
        self._rows_total = rows_total
        self.achieved_hz = rows_total / self._run_seconds if self._run_seconds > 0 else 0.0
        self.avg_predict_ms = predict_ms_total / n if n else 0.0
