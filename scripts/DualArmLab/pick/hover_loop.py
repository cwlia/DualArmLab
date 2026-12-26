"""单块悬停或 ACT 接管前，依据实测关节角进行有界的末端纠偏。"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from .. import s_handoff
from ..hover_trial import TRIAL_GAP_MM
from ..interface import FPS
from .plan import Path

if TYPE_CHECKING:
    from ..hover_vision import Cube
    from .plan import Planner
    from .scene import Scene
    from .task import Task


TOLERANCE_MM = 2.0
MAX_ROUNDS = 6
MAX_TOTAL_DEG = np.array([3.0, 2.0, 6.0, 2.0])
MAX_STEP_DEG = 1.5
TIMEOUT_NS = 8_000_000_000


def _plan(
    planner: Planner, scene: Scene, target: Cube, initial: np.ndarray, command: np.ndarray, actual: np.ndarray
) -> np.ndarray:
    # 以实测开度和腕部滚转解逆运动学，保持规划俯仰。仅把增量叠加到上次请求。
    goal = target.top_mm + [0, 0, TRIAL_GAP_MM]
    reference = planner.arm.solve(actual, goal, float(initial[1:4].sum()))
    delta = (reference[:4] - actual[:4]) * 0.7
    delta /= max(1.0, abs(delta).max() / MAX_STEP_DEG)
    end = command.copy()
    end[:4] += delta
    if not np.isfinite(end).all() or np.any(abs(end[:4] - initial[:4]) > MAX_TOTAL_DEG):
        raise ValueError("S 纠偏累计量超限")
    # 限制关节速度及末端速度。预检指令路径与假设同步响应的反馈路径。
    n = max(6, math.ceil(1.5 * FPS * abs(delta).max() / min(8.0, planner.arm.speed_deg_s)))
    t = np.linspace(0, 1, n + 1)[:, None]
    path = command + (end - command) * (t * t * (3 - 2 * t))
    for rows in (path, actual + (path - command)):
        if rows[:, 2].min() < -36 or abs(rows[:, 3]).max() > 90:
            raise ValueError("S 纠偏超出 J3 或 J4 试停范围")
        planner.check([Path("S_refine", rows)], scene, target)
    return path[1:]


def refine(task: Task, scene: Scene, target: Cube) -> None:
    """等待连续稳定的反馈。超时、接触、偏差扩大或无改善均停止，禁止假报到达。"""
    io = task.io
    initial = task.command.copy()
    started = io.feedback.state_ns
    goal = target.top_mm + [0, 0, TRIAL_GAP_MM]

    def measure() -> np.ndarray:
        fb = io.feedback
        if not np.isfinite(fb.state).all() or fb.state_ns - started > TIMEOUT_NS:
            raise ValueError("S 纠偏反馈无效或超时")
        delta = task.centre() - target.top_mm
        if not s_handoff.accepts(
            delta[2], np.linalg.norm(delta[:2]), fb.state[5],
            contact=fb.contact, target_opening=task.planner.opening,
        ):
            raise ValueError("S 纠偏超出原交接范围或发生接触")
        return delta - [0, 0, TRIAL_GAP_MM]

    def step(q: np.ndarray) -> np.ndarray:
        stamp = io.feedback.state_ns
        task._tick("S_refine", q)
        if io.feedback.state_ns <= stamp:
            raise ValueError("S 纠偏反馈未更新")
        return measure()

    previous = math.inf
    measure()
    for iteration in range(MAX_ROUNDS + 1):
        samples = np.array([step(task.command) for _ in range(FPS // 3)])
        window = samples[-5:]
        if np.max(np.linalg.norm(window - window[-1], axis=1)) > 0.8:
            raise ValueError("S 纠偏反馈未稳定")
        error = float(np.linalg.norm(window, axis=1).max())
        io.event(
            "S_refine", iteration=iteration, goal_mm=goal.tolist(), error_mm=window[-1].tolist(),
            worst_mm=error, adjustment_deg=(task.command[:4] - initial[:4]).tolist(),
        )
        if error <= TOLERANCE_MM:
            return
        if error > 25 or error > previous - 0.25 or iteration == MAX_ROUNDS:
            raise ValueError("S 纠偏未收敛，停止追加修正")
        previous = error
        actual = io.feedback.state.copy()
        path = io.compute(partial(_plan, task.planner, scene, target, initial, task.command.copy(), actual))
        if np.linalg.norm(measure() - window[-1]) > 0.8:
            raise ValueError("S 纠偏规划时反馈已变化")
        for q in path:
            if np.linalg.norm(step(q)) > previous + 2:
                raise ValueError("S 纠偏过程中偏差扩大")
