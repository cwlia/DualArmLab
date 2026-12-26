"""方块对边和 S–H 动作约束。只使用主摄目标、关节反馈和模型请求。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..hover_vision import Cube, square_yaw
from ..interface import FPS

if TYPE_CHECKING:
    from ..hover_plan import Arm

YAW_RECHECK = 5.0
YAW_AT_S = 4.0
YAW_AT_CLOSE = 6.0
SOFT_TIP_MM = 8.0
MAX_CLOSE_XY_MM = 6.0


def check_yaws(old: float | None, new: float | None) -> None:
    if old is None or new is None or not math.isfinite(old) or not math.isfinite(new):
        raise ValueError("预检或复拍缺少目标方向，请重新识别")
    if abs(square_yaw(new - old)) > YAW_RECHECK:
        raise ValueError("复拍发现目标转动，原对边方向已失效")


def direction(cube: Cube) -> float:
    if cube.yaw_deg is None or not math.isfinite(cube.yaw_deg):
        raise ValueError("缺少稳定的六帧方块方向，请重新识别")
    return cube.yaw_deg


def edge_error(tips: np.ndarray, cube: Cube) -> float:
    # 正方形的一条边平行于另一对边的法向。投影两指的闭合轴，避免直接把 J5 当作偏航角。
    line = tips[1, :2] - tips[0, :2]
    if not np.isfinite(line).all() or np.linalg.norm(line) < 1:
        raise ValueError("无法估计夹爪方向")
    return square_yaw(math.degrees(math.atan2(line[1], line[0])) - direction(cube))


def turn_at_s(arm: Arm, start: np.ndarray, cube: Cube) -> np.ndarray:
    """固定中点和俯仰，在离桌高位联动解算 J5，优先选择小转角。"""
    centre = arm.forward(start).mean(axis=0)
    pitch = float(start[1:4].sum())
    guess = start.copy()

    def solve(roll: float) -> np.ndarray:
        q = start.copy()
        q[4] = roll
        return arm.solve(q, centre, pitch)

    for _ in range(6):
        error = edge_error(arm.forward(guess), cube)
        if abs(error) <= 0.1:
            break
        step = -math.copysign(0.1, error)
        probe = solve(guess[4] + step)
        slope = square_yaw(edge_error(arm.forward(probe), cube) - error) / step
        if abs(slope) < 0.4:
            raise ValueError("S 点转腕解算不稳定")
        turn = guess[4] - error / slope
        if abs(turn - start[4]) > 55:
            raise ValueError("S 点对边转角过大")
        guess = solve(turn)
    if abs(edge_error(arm.forward(guess), cube)) > 0.1:
        raise ValueError("转腕后未对边")
    if guess[4] == start[4]:
        return start[None].copy()
    path = arm.segment(start, centre, pitch, roll=guess[4])
    tips = np.array([arm.forward(q) for q in path])
    if (
        np.linalg.norm(tips.mean(axis=1) - centre, axis=1).max() > 0.3
        or tips[:, :, 2].min() - cube.top_mm[2] < 30
        or np.max(abs(path[:, 3])) > 90
        or path[:, 2].min() < -36
        or abs(edge_error(tips[-1], cube)) > 0.2
    ):
        raise ValueError("S 点转腕路径、中点或方向未通过校验")
    return path


@dataclass
class GraspWindow:
    """限制原版 ACT 的增量，不生成替代抓取轨迹。每个目标单独创建。"""

    target: Cube
    table: float
    closing: bool = False
    blocked: int = 0
    braking: int = 0
    stalled: int = 0

    def constrain(self, arm: Arm, obs, previous: np.ndarray, centre: np.ndarray, v: np.ndarray) -> None:
        q = obs.state
        tips = arm.forward(q)
        heights = tips[:, 2] - self.table
        neutral = q.copy()
        neutral[5] = 20.0
        neutral_tips = arm.forward(neutral)
        error = edge_error(neutral_tips, self.target)
        if heights.min() < 3 or not np.isfinite(heights).all():
            raise ValueError("最低指尖反馈不满足 3 mm 桌面净空")
        if obs.contact:
            if not self.closing:
                raise ValueError("未到闭爪窗口即发生接触")
            # 接触后持续要求下压会累积俯仰和横向位移，超时则交还控制器停止。
            self.stalled = self.stalled + 1 if heights.min() < 24 and v[2] <= 0 else 0
            if self.stalled >= FPS:
                raise ValueError("夹持后连续请求下压且没有上抬，停止抓取")
            v[2] = max(0.0, v[2])
            return
        # 夹爪一侧活动。横向限制使用 20% 张开时的虚拟中点，不能跟着 J6 移动目标。
        if abs(error) > YAW_AT_CLOSE:
            raise ValueError("ACT 抓取时对边角度偏移过大")
        offset = centre[:2] - self.target.top_mm[:2]
        future = offset + v[:2]
        radius = max(3.0, float(np.linalg.norm(offset)))
        if np.linalg.norm(future) > radius:
            v[:2] = future * (radius / np.linalg.norm(future)) - offset
        # 取两指中较低的一侧限速。将位置误差和命令先行都计入减速距离。
        planned = previous.copy()
        planned[5] = q[5]
        low = min(float(heights.min()), float(arm.forward(planned)[:, 2].min() - self.table))
        if v[2] < 0:
            limit = max(0.0, (low - SOFT_TIP_MM) * 0.25)
            if -v[2] > limit:
                v[2] = -limit
                self.braking += 1
        if v[5] >= 19.8:
            # 回到张开容差内即取消本次闭合，下次请求须重新用实测中点验窗。
            self.closing = False
            v[5] = 20.0
            return
        # 单侧活动指闭合时实测中点会移动，用同一反馈姿态的张开中点检查手腕漂移。
        reference = neutral_tips if self.closing else tips
        xy = float(np.linalg.norm(reference.mean(axis=0)[:2] - self.target.top_mm[:2]))
        ready = (
            low >= 6 and heights.max() <= 18 and xy <= MAX_CLOSE_XY_MM
            and abs(edge_error(tips, self.target)) <= YAW_AT_CLOSE
        )
        if ready:
            self.closing = True
        elif self.closing:
            raise ValueError("接触前已离开闭爪窗口，停止抓取")
        else:
            self.blocked += 1
            # 不让高位误闭触发空抓后的上抬。继续下降仍须由 ACT 本身给出。
            v[2] = min(v[2], 0.0)
            v[5] = 20.0
