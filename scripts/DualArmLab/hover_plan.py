"""SO-101 自由空间接近。全部位置使用 base_link 下的 mm，关节向量始终为原始角度和开度。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .geometry import numbers
from .hover_vision import SIDE_MM
from .interface import FPS, HOVER_TRIAL_SPEEDS

if TYPE_CHECKING:
    from .pose import FollowerFK

GAP_MM = 60.0
HOLD_FRAMES = 3 * FPS
SPEED_MM_S = 45.0
SPEED_DEG_S = 18.0
_MIN_DOWN_COS = 0.85
MAX_DOWN_TILT_DEG = math.degrees(math.acos(_MIN_DOWN_COS))
# J2–J4 俯仰合计由路径给出。固定 J5 和 J6，保留三维位置的三个自由度。
_AXES = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, -1, 0, 0], [0, 0, 1, -1, 0, 0]])
# web-twin 原装从臂的掌部、腕摄及支架在工具坐标系中的近似包围盒（mm）。
# 翻腕时这些部件可能低于指尖。仅用于静态桌面、底座与已识别方块的局部检查。
_HAND_LOW = np.array([[-39, -28, -100], [-28, 22, -117]])
_HAND_HIGH = np.array([[28, 25, -52], [8, 89, -70]])
# SO-101 的 shoulder_pan 相对 base_link 的 X 偏移，仅用于悬停逆解初值。
_PAN_X_MM = 38.8353


def _check_turn(frame: np.ndarray, cube: np.ndarray) -> None:
    rotation = frame[:3, :3]
    centres = frame[:3, 3] * 1000 + ((_HAND_LOW + _HAND_HIGH) / 2) @ rotation.T
    radii = ((_HAND_HIGH - _HAND_LOW) / 2) @ abs(rotation.T)
    low, high = centres - radii, centres + radii
    table = cube[2] - SIDE_MM
    if low[:, 2].min() <= table:
        raise ValueError("转腕时掌部或腕摄可能碰到桌面")
    if np.any(np.all((high >= [-31, -56, table]) & (low <= [65, 56, 70]), axis=1)):
        raise ValueError("转腕时掌部或腕摄可能碰到底座")
    radius = SIDE_MM / math.sqrt(2)
    if np.any(
        np.all((high >= cube - [radius, radius, SIDE_MM]) & (low <= cube + [radius, radius, 0]), axis=1)
    ):
        raise ValueError("转腕时掌部或腕摄可能碰到方块")


@dataclass(frozen=True)
class PathPlan:
    outbound: np.ndarray
    tips_mm: np.ndarray
    lift_end: int
    # 首次抵达示教起点的帧。其后停稳一秒再出发，回程也经过此点。
    ready_index: int | None = None
    # 仅在已记录指尖触桌时使用，保存离桌第一段的模型读数。其余段始终使用标定桌面。
    contact_z_mm: float | None = None
    turn_on_approach: bool = False

    def one_way(self) -> np.ndarray:
        """只去程。给到位检查留出一秒静止时间，再由执行器监测末帧。"""
        return np.vstack((self.outbound, np.repeat(self.outbound[-1:], FPS, axis=0)))

    def round_trip(self, *, to_start: bool = False) -> np.ndarray:
        """悬停三秒后按原路退回。试停只反向走示教起点至方块的段，跳过起步和离桌段。"""
        begin = 0
        if to_start:
            if self.ready_index is None or self.ready_index + FPS >= len(self.outbound) - 1:
                raise ValueError("回位需要经过示教起点的完整接近轨迹")
            # then 在起点停一秒，接近首帧仍是该点。
            begin = self.ready_index + FPS
            if not np.array_equal(self.outbound[begin], self.outbound[self.ready_index]):
                raise ValueError("回位目标与示教起点不一致")
        hold = np.repeat(self.outbound[-1:], HOLD_FRAMES, axis=0)
        settle = np.repeat(self.outbound[begin : begin + 1], FPS, axis=0)
        return np.vstack((self.outbound, hold, self.outbound[begin:-1][::-1], settle))

    def then(self, approach: PathPlan) -> PathPlan:
        """到达示教点后停一秒，两段必须在同一六轴目标衔接。"""
        if not np.array_equal(self.outbound[-1], approach.outbound[0]):
            raise ValueError("起点与接近轨迹不连续")
        return PathPlan(
            np.vstack((self.outbound, np.repeat(self.outbound[-1:], FPS - 1, axis=0), approach.outbound)),
            np.vstack((self.tips_mm, np.repeat(self.tips_mm[-1:], FPS - 1, axis=0), approach.tips_mm)),
            self.lift_end,
            ready_index=self.ready_index,
            contact_z_mm=self.contact_z_mm,
            turn_on_approach=approach.turn_on_approach,
        )

    def check_cube(self, cube: np.ndarray) -> None:
        distances = np.linalg.norm(self.tips_mm[:, :, :2] - cube[:2], axis=2)
        near = distances.min(axis=1) < 70
        if np.any(self.tips_mm[near, :, 2] < cube[2] + 35):
            raise ValueError("指尖进入方块周围 70 mm 时，距顶面不足 35 mm")


class Arm:
    speeds = HOVER_TRIAL_SPEEDS

    def __init__(
        self,
        fk: FollowerFK,
        tips_mm: object,
        j3_deg: float = 0.0,
        *,
        single_probe: bool = False,
        trial_speed: float | None = None,
    ) -> None:
        self.fk = fk
        if trial_speed is not None and trial_speed not in self.speeds:
            raise ValueError(f"不支持该规划倍速，可选 {tuple(self.speeds)}")
        self.speed_deg_s, self.speed_mm_s = (
            (SPEED_DEG_S, SPEED_MM_S) if trial_speed is None else self.speeds[trial_speed]
        )
        self.tips = numbers(tips_mm, (1 if single_probe else 2, 3), "指尖工具坐标 mm")
        self.offset = float(numbers(j3_deg, (), "J3 模型补偿"))
        self.limits = np.stack(list(fk.limits.values()))
        if abs(self.offset) > 10 or np.max(np.linalg.norm(self.tips, axis=1)) > 60:
            raise ValueError("请复核 J3 角度及指尖偏移单位")

    def check_limits(self, raw: np.ndarray, model: np.ndarray) -> None:
        for q in (raw, model):
            margin = np.minimum(q[:5] - self.limits[:, 0], self.limits[:, 1] - q[:5])
            if margin.min() < 1:
                raise ValueError(f"J{margin.argmin() + 1} 距模型限位不足 1°，请调整起点或将方块移近底座")

    def tip_offsets(self, opening: float) -> np.ndarray:
        return self.tips

    def forward(
        self,
        raw: np.ndarray,
        *,
        check: bool = True,
        require_down: bool = True,
        entry_cube: np.ndarray | None = None,
    ) -> np.ndarray:
        model = raw.copy()
        model[2] += self.offset
        if check:
            self.check_limits(raw, model)
        pose = np.asarray(self.fk.compute(model)["T_base_tool"])
        if check and require_down and pose[2, 2] > -_MIN_DOWN_COS:
            tilt = math.degrees(math.acos(np.clip(-pose[2, 2], -1, 1)))
            raise ValueError(
                f"接近方块时夹爪偏离竖直向下 {tilt:.3f}°，上限 {MAX_DOWN_TILT_DEG:.3f}°，"
                f"超出 {tilt - MAX_DOWN_TILT_DEG:.3g}°"
            )
        if entry_cube is not None and pose[2, 2] > -_MIN_DOWN_COS:
            _check_turn(pose, entry_cube)
        return pose[:3, 3] * 1000 + self.tip_offsets(raw[5]) @ pose[:3, :3].T

    def solve(
        self, seed: np.ndarray, point: np.ndarray, pitch: float, *, require_down: bool = True
    ) -> np.ndarray:
        """从上一个路径点迭代，拒绝奇异解和跨分支跳变，不对越界角做截断。"""
        q = seed.copy()
        q[3] = pitch - q[1] - q[2]
        for _ in range(12):
            centre = self.forward(q, check=False).mean(axis=0)
            delta = point - centre
            if np.linalg.norm(delta) < 0.02:
                self.forward(q, require_down=require_down)
                return q
            jac = np.column_stack(
                [(self.forward(q + v * 0.01, check=False).mean(axis=0) - centre) / 0.01 for v in _AXES]
            )
            if np.linalg.cond(jac) > 100:
                break
            step = np.linalg.solve(jac, delta) @ _AXES
            q += step / max(1.0, np.max(np.abs(step)) / 4.0)
        raise ValueError("无法连续到达悬停点，试着把方块移近底座")

    def segment(
        self,
        seed: np.ndarray,
        end: np.ndarray,
        pitch: float,
        *,
        roll: float | None = None,
        require_down: bool = True,
    ) -> np.ndarray:
        """每 4 mm 解一次 IK，在关节空间插值并平滑启停。之后逐帧用 FK 复核。"""
        origin = self.forward(seed, require_down=require_down).mean(axis=0)
        length = np.linalg.norm(end - origin)
        start_pitch = sum(seed[1:4])
        roll_delta = 0.0 if roll is None else roll - seed[4]
        if abs(roll_delta) > 180:
            raise ValueError("J5 不能跨越单圈边界")
        count = max(
            1, math.ceil(length / 4), math.ceil(abs(pitch - start_pitch) / 2), math.ceil(abs(roll_delta) / 2)
        )
        knots = [seed]
        for r in np.arange(1, count + 1) / count:
            guess = knots[-1].copy()
            guess[4] = seed[4] + r * roll_delta
            q = self.solve(
                guess,
                origin + r * (end - origin),
                start_pitch + r * (pitch - start_pitch),
                require_down=require_down,
            )
            if np.max(abs(q - knots[-1])) > 8:
                raise ValueError("相邻逆解跳变过大，取消本次规划")
            knots.append(q)
        max_change = np.max(abs(np.diff(knots, axis=0))) * count
        seconds = max(length / self.speed_mm_s, max_change / self.speed_deg_s)
        n = max(2, math.ceil(1.6 * FPS * seconds))
        time = np.linspace(0, 1, n + 1)
        schedule = time**2 * (3 - 2 * time) * count
        return np.column_stack([np.interp(schedule, np.arange(count + 1), col) for col in np.array(knots).T])

    def via_start(
        self,
        live: object,
        reference: object,
        cube_top_mm: object,
        *,
        pitch_deg: float = 78.0,
        gap_mm: float = GAP_MM,
        contact_z_mm: float | None = None,
    ) -> PathPlan:
        """从静止反馈出发，先竖直离桌，经过示教起点再接近本次目标。全程保留实时 J6。"""
        seed = numbers(live, (6,), "开机关节")
        ready = numbers(reference, (6,), "示教起点")
        cube = numbers(cube_top_mm, (3,), "方块顶心")
        ready[5] = seed[5]
        outbound = self.plan(ready, cube, pitch_deg=pitch_deg, gap_mm=gap_mm)
        if np.array_equal(seed, ready):
            return outbound
        entry = self.to_start(seed, ready, cube, contact_z_mm=contact_z_mm)
        return entry.then(outbound)

    def _joint_transfer(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """在离桌后转腕。按实际旋转轨迹的指尖速度调整帧数，不跨单圈边界。"""
        delta = end - start
        if abs(delta[4]) > 180 or delta[5] != 0:
            raise ValueError("回起点时 J5 跨圈或 J6 开度变化")
        n = max(2, math.ceil(1.6 * FPS * np.max(abs(delta)) / self.speed_deg_s))
        for _ in range(3):
            t = np.linspace(0, 1, n + 1)
            path = start + (t**2 * (3 - 2 * t))[:, None] * delta
            path[-1] = end
            tips = np.stack([self.forward(q, require_down=False) for q in path])
            peak = np.linalg.norm(np.diff(tips, axis=0), axis=2).max() * FPS
            if peak <= self.speed_mm_s:
                return path
            n = math.ceil(n * peak / self.speed_mm_s * 1.05)
        raise ValueError("回起点转腕段的指尖速度超限")

    def to_start(
        self,
        live: object,
        reference: object,
        cube_top_mm: object,
        *,
        contact_z_mm: float | None = None,
        reorient: bool = False,
    ) -> PathPlan:
        """仅从实测停放位抬起、移动到示教起点。方块仅用于净空检查。"""
        seed = numbers(live, (6,), "开机关节")
        ready = numbers(reference, (6,), "示教起点")
        cube = numbers(cube_top_mm, (3,), "方块顶心")
        ready[5] = seed[5]
        initial = self.forward(seed, require_down=not reorient)
        origin = initial.mean(axis=0)
        target = self.forward(ready, require_down=not reorient, entry_cube=cube if reorient else None)
        finish = target.mean(axis=0)
        table = cube[2] - SIDE_MM
        low = float(initial[:, 2].min())
        if contact_z_mm is not None and not (
            abs(contact_z_mm - table) <= 5 and abs(low - contact_z_mm) <= 0.5
        ):
            raise ValueError("指尖偏离本次触桌记录，请复核停放姿态")
        if (low < table and contact_z_mm is None) or target[:, 2].min() < table + 20:
            raise ValueError("开机位置低于桌面或示教起点过低，请复核桌面和指尖高度")
        if np.linalg.norm(finish[:2] - origin[:2]) > 280:
            raise ValueError("开机位置距示教起点过远")
        if reorient and np.array_equal(seed, ready):
            path = PathPlan(seed[None], initial[None], 0, ready_index=0)
            path.check_cube(cube)
            return path
        lift = origin.copy()
        lift[2] += max(0.0, table + 22 - initial[:, 2].min())
        first = self.segment(seed, lift, sum(seed[1:4]), require_down=not reorient)
        # 先试已有的向下直线过渡。只有单程试停可改用离桌后按关节插值的转腕路线。
        try:
            transfer = self.segment(first[-1], finish, sum(ready[1:4]), roll=ready[4])
            if np.max(abs(transfer[-1] - ready)) > 0.1:
                raise ValueError("逆解与已保存的关节姿态不一致，取消回起点")
            transfer[-1] = ready
            path = self._entry(first, transfer, cube, contact_z_mm, reorient=False)
            if reorient:
                path.check_cube(cube)
            return path
        except ValueError:
            if not reorient:
                raise

        # 去高位时先尝试直接翻腕。低位起步若会扫过方块，则先分段抬肩，逐条复核全程净空。
        rising = finish[2] >= lift[2] or np.max(abs(first[-1] - ready)) < 1
        for raise_deg in (0, 15, 25, 40) if rising else (15, 0):
            staging = (first[-1] if rising else ready).copy()
            staging[1] -= raise_deg
            try:
                if raise_deg:
                    turn = self._joint_transfer(first[-1], staging)
                    transfer = np.vstack((turn, self._joint_transfer(staging, ready)[1:]))
                else:
                    transfer = self._joint_transfer(first[-1], ready)
                path = self._entry(first, transfer, cube, contact_z_mm, reorient=True)
                path.check_cube(cube)
                return path
            except ValueError as exc:
                reason = str(exc)
        raise ValueError(f"不能从当前姿态回起点。{reason}")

    def _entry(
        self,
        first: np.ndarray,
        transfer: np.ndarray,
        cube: np.ndarray,
        contact_z_mm: float | None,
        *,
        reorient: bool,
    ) -> PathPlan:
        table = cube[2] - SIDE_MM
        entry = np.vstack((first, transfer[1:]))
        tips = np.stack([self.forward(q, require_down=not reorient, entry_cube=cube) for q in entry])
        centres = tips.mean(axis=1)
        if (
            np.linalg.norm(centres[: len(first), :2] - centres[0, :2], axis=1).max() > 0.2
            or np.diff(tips[: len(first), :, 2], axis=0).min() < -0.05
            or tips[len(first) - 1 :, :, 2].min() < table + 19
        ):
            raise ValueError("无法先竖直抬起并保持回起点净空")
        distances = np.linalg.norm(tips[:, :, :2] - cube[:2], axis=2)
        if np.any(tips[:, :, 2][distances < 50] < cube[2] + 30):
            raise ValueError("回起点路线经过方块，请将方块放到其他位置")
        self.check_speed(entry, centres)
        return PathPlan(entry, tips, len(first) - 1, ready_index=len(entry) - 1, contact_z_mm=contact_z_mm)

    def check_speed(self, path: np.ndarray, centres: np.ndarray) -> None:
        if (
            np.max(abs(np.diff(path, axis=0))) * FPS > self.speed_deg_s
            or np.max(np.linalg.norm(np.diff(centres, axis=0), axis=1)) * FPS > self.speed_mm_s
        ):
            raise ValueError("轨迹速度超过预设上限")

    def plan(
        self,
        state: object,
        cube_top_mm: object,
        *,
        pitch_deg: float = 78.0,
        gap_mm: float = GAP_MM,
        allow_high_start: bool = False,
    ) -> PathPlan:
        seed = numbers(state, (6,), "起点关节")
        cube = numbers(cube_top_mm, (3,), "方块顶心")
        table = cube[2] - SIDE_MM
        initial = self.forward(seed, require_down=not allow_high_start)
        start = initial.mean(axis=0)
        if initial[:, 2].min() - table < 3:
            raise ValueError("起点指尖太低，请支撑从臂，让两指悬空后再预演")
        if np.linalg.norm(start[:2] - cube[:2]) > 280:
            raise ValueError("本次接近距离超过 280 mm，请缩短距离")
        if not np.isfinite(gap_mm) or gap_mm < GAP_MM:
            raise ValueError("悬停净空不得低于预设值")
        target = cube.copy()
        target[2] += gap_mm
        if not 60.0 <= pitch_deg <= 78.0:
            raise ValueError("悬停俯仰角超出向下接近范围")
        final_pitch = pitch_deg - self.offset
        if start[2] > target[2] + 0.1:
            if not allow_high_start:
                raise ValueError("起点高于悬停面，此模式不自动向下接近")
            # 从高位直接转腕至向下的悬停解。初值只供逆解迭代，绝不下发。
            guess = seed.copy()
            guess[:3] = [-math.degrees(math.atan2(target[1], target[0] - _PAN_X_MM)), 0, 0]
            end = self.solve(guess, target, final_pitch)
            path = self._joint_transfer(seed, end)
            tips = np.stack([self.forward(q, require_down=False, entry_cube=cube) for q in path])
            centres = tips.mean(axis=1)
            if tips[:, :, 2].min() < table + 32 or np.linalg.norm(centres[-1] - target) > 0.1:
                raise ValueError("高位接近时净空或终点误差不符合要求")
            self.check_speed(path, centres)
            result = PathPlan(path, tips, 0, turn_on_approach=True)
            result.check_cube(cube)
            return result
        # 折叠起点直接抬到全高会耗尽 J4 余量。先竖直抬起，再斜升，最后水平接近。
        lift = start.copy()
        lift[2] = max(start[2], table + 40)
        approach = lift + (target - lift) * 0.55
        approach[2] = target[2]
        pitch = sum(seed[1:4])
        first = self.segment(seed, lift, pitch)
        rise = self.segment(first[-1], approach, pitch + (final_pitch - pitch) * 0.55)
        last = self.segment(rise[-1], target, final_pitch)
        path = np.vstack((first, rise[1:], last[1:]))
        tips = np.stack([self.forward(q) for q in path])
        centres = tips.mean(axis=1)
        lower = tips[:, :, 2].min(axis=1)
        near_cube = np.linalg.norm(centres[:, :2] - cube[:2], axis=1) < 50
        if lower.min() < table + 3 or np.any(lower[near_cube] < cube[2] + 30):
            raise ValueError("路径贴近桌面或方块，取消接近")
        if np.any(lower[len(first) - 1 :] < table + 32) or np.linalg.norm(centres[-1] - target) > 0.1:
            raise ValueError("路径净空或终点误差不符合要求")
        self.check_speed(path, centres)
        return PathPlan(path, tips, len(first) - 1)
