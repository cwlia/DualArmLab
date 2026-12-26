"""单块悬停或 ACT 接管前，依据实测关节角进行有界的末端纠偏。"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from .. import joint_ranges, s_handoff
from ..hover_trial import TRIAL_GAP_MM
from ..interface import FPS
from .plan import Path

if TYPE_CHECKING:
    from ..hover_vision import Cube
    from .plan import Planner
    from .scene import Scene
    from .task import Task


TOLERANCE_MM = 3.0  # S 到 ACT 交接，首次动作前也按此值复核
HOVER_ONLY_TOLERANCE_MM = 2.0
MAX_ROUNDS = 6
MAX_TOTAL_DEG = np.array([3.0, 2.0, 6.0, 2.0])
MAX_STEP_DEG = 1.5
TIMEOUT_NS = 8_000_000_000
_J3_TICK_DEG = 360.0 / joint_ranges.MAX_COUNT
_RESPONSE_SAMPLES = (0.25, 1.0, 1.5)  # 仅用于运动学试算，到位仍看实测反馈


def _finish_j3(
    planner: Planner,
    goal: np.ndarray,
    actual: np.ndarray,
    command: np.ndarray,
    initial: np.ndarray,
    nominal: float,
    tolerance: float,
) -> float | None:
    """低于 S 且有负载跟随差时，选响应不足或偏大时预测误差都较小的 J3 单轴步长。"""
    if not -1.0 < nominal < 0 or actual[2] - command[2] < MAX_STEP_DEG:
        return None
    error = planner.arm.forward(actual).mean(0) - goal
    distance = float(np.linalg.norm(error))
    if error[2] >= 0 or not tolerance < distance <= tolerance + 1.0:
        return None
    best: float | None = None
    score = math.inf
    # 按整刻度枚举，至少比原小步多一格。三种响应均需改善，取最坏误差最小的候选。
    for ticks in range(1, math.floor(MAX_STEP_DEG / _J3_TICK_DEG) + 1):
        step = -ticks * _J3_TICK_DEG
        if step > nominal - _J3_TICK_DEG or abs(command[2] + step - initial[2]) > MAX_TOTAL_DEG[2]:
            continue
        worst = 0.0
        for response in _RESPONSE_SAMPLES:
            pose = actual.copy()
            pose[2] += response * step
            try:
                residual = planner.arm.forward(pose).mean(0) - goal
            except ValueError:
                break
            worst = max(worst, float(np.linalg.norm(residual)))
            if residual[2] <= error[2] or worst > min(tolerance, distance - 0.25):
                break
        else:
            if worst < score:
                best, score = step, worst
    return best


def _checked_path(
    planner: Planner,
    scene: Scene,
    target: Cube,
    initial: np.ndarray,
    command: np.ndarray,
    actual: np.ndarray,
    delta: np.ndarray,
    *,
    single_j3: bool = False,
) -> np.ndarray:
    end = command.copy()
    end[:4] += delta
    if not np.isfinite(end).all() or np.any(abs(end[:4] - initial[:4]) > MAX_TOTAL_DEG):
        raise ValueError("S 纠偏累计量超限")
    # 限制关节速度及末端速度。预检指令路径与假设同步响应的反馈路径。
    n = max(6, math.ceil(1.5 * FPS * abs(delta).max() / min(8.0, planner.arm.speed_deg_s)))
    t = np.linspace(0, 1, n + 1)[:, None]
    path = command + (end - command) * (t * t * (3 - 2 * t))
    checks = [path, actual + (path - command)]
    if single_j3:
        checks.append(actual + max(_RESPONSE_SAMPLES) * (path - command))
    for rows in checks:
        if rows[:, 2].min() < -36 or abs(rows[:, 3]).max() > 90:
            raise ValueError("S 纠偏超出 J3 或 J4 试停范围")
        planner.check([Path("S_refine", rows)], scene, target)
    return path[1:]


def _plan(
    planner: Planner,
    scene: Scene,
    target: Cube,
    initial: np.ndarray,
    command: np.ndarray,
    actual: np.ndarray,
    *,
    finish_mm: float | None = None,
) -> np.ndarray:
    # 以实测开度和腕部滚转解逆运动学，保持规划俯仰。仅把增量叠加到上次请求。
    goal = target.top_mm + [0, 0, TRIAL_GAP_MM]
    reference = planner.arm.solve(actual, goal, float(initial[1:4].sum()))
    delta = (reference[:4] - actual[:4]) * 0.7
    delta /= max(1.0, abs(delta).max() / MAX_STEP_DEG)
    path = _checked_path(planner, scene, target, initial, command, actual, delta)
    if finish_mm is None:
        return path
    step = _finish_j3(planner, goal, actual, command, initial, float(delta[2]), finish_mm)
    if step is None:
        return path
    return _checked_path(
        planner, scene, target, initial, command, actual, np.array([0.0, 0.0, step, 0.0]), single_j3=True
    )


def refine(task: Task, scene: Scene, target: Cube) -> None:
    """等待连续稳定的反馈。超时、接触、偏差扩大或无改善均停止，禁止假报到达。"""
    io = task.io
    tolerance = TOLERANCE_MM if task.options.refined_grasp else HOVER_ONLY_TOLERANCE_MM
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
    last_j3: tuple[float, float] | None = None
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
        if error <= tolerance:
            return
        if error > 25 or error > previous - 0.25 or iteration == MAX_ROUNDS:
            raise ValueError("S 纠偏未收敛，停止追加修正")
        previous = error
        actual = io.feedback.state.copy()
        command = task.command.copy()
        # 仅上一轮已经证实同向响应且误差收敛时，才在最后 1 mm 范围内尝试。
        # 不在停滞、反向或超限后追加动作，不改变轮数、时限和验收条件。
        finish = (
            last_j3 is not None
            and error <= tolerance + 1.0
            and last_j3[0] - command[2] >= 0.25
            and last_j3[1] - actual[2] >= 0.25
        )
        last_j3 = (float(command[2]), float(actual[2]))
        path = io.compute(
            partial(
                _plan, task.planner, scene, target, initial, command, actual,
                finish_mm=tolerance if finish else None,
            )
        )
        if np.linalg.norm(measure() - window[-1]) > 0.8:
            raise ValueError("S 纠偏规划时反馈已变化")
        if finish and np.array_equal(path[-1, [0, 1, 3]], command[[0, 1, 3]]) and path[-1, 2] < command[2]:
            io.event(
                "S_j3_step", step_deg=float(path[-1, 2] - command[2]),
                tracking_deg=float(actual[2] - command[2]), before_mm=error,
            )
        for q in path:
            if np.linalg.norm(step(q)) > previous + 2:
                raise ValueError("S 纠偏过程中偏差扩大")
