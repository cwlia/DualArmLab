"""SO-101 腕部启动检查。试算值仅供预演，上力前必须读回真实的单圈位置。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import teleop_guard as guard
    from .joints import JOINTS, joint_label, joint_values
else:
    import teleop_guard as guard
    from joints import JOINTS, joint_label, joint_values

if TYPE_CHECKING:
    from collections.abc import Callable

    from lerobot.motors import SerialMotorsBus

    from .motion_log import MotionLog

WRISTS = ("wrist_flex", "wrist_roll")
TURN = 4096


def _stationary(reference: dict[str, int], current: dict[str, int]) -> None:
    if any(abs(current[n] - reference[n]) > 2 for n in JOINTS):
        raise ValueError(f"腕部圈数复核时位置与预期不符，取消上力。实测 {joint_values(current)}")


@dataclass
class WristTurns:
    """仅在本次启动的采样、确认和复核之间传递，绝不从文件恢复。"""

    follower: bool = True
    offsets: dict[str, int] = field(default_factory=dict, init=False)

    @property
    def role(self) -> str:
        return "从臂" if self.follower else "主臂"

    def _check_support(self, bus: SerialMotorsBus) -> None:
        phase = guard._read(bus, "Phase")
        for name in self.offsets:
            if phase[name] & 0x10:
                raise ValueError(f"{joint_label(name)} 未使用单圈反馈，不自动清圈")
            if not getattr(bus._definition(name), "supports_turn_count_reset", False):
                raise ValueError(f"{joint_label(name)} 驱动不支持清圈，需 rustypot 1.14 以上及兼容舵机")
        if not callable(getattr(bus._connected_bus, "reset_turn_count", None)):
            raise ValueError("缺少 reset_turn_count，需 rustypot 1.14 以上")

    def planned(self, raw: dict[str, int]) -> dict[str, int]:
        return {n: value - self.offsets.get(n, 0) for n, value in raw.items()}

    def read(self, bus: SerialMotorsBus) -> dict[str, int]:
        """仍检查六轴故障、模式和卸力状态。圈数或其它轴异常不得被试算掩盖。"""
        try:
            actual = guard._positions(bus, follower=self.follower, torque=0)
        except guard.PositionRangeError as exc:
            actual = exc.raw
        guard._check_position_ranges(bus, self.planned(actual), follower=self.follower)
        return actual

    def inspect(
        self, bus: SerialMotorsBus, error: guard.PositionRangeError, *, j5_only: bool = False
    ) -> None:
        """仅接受恰好相差一圈且校正后在校准行程内的 STS3215。"""
        if error.follower != self.follower or self.offsets:
            raise error
        raw = error.raw
        for name in (WRISTS if self.follower and not j5_only else ("wrist_roll",)):
            value = raw[name]
            if 0 <= value < TURN:
                continue
            motor = bus.motors[name]
            if motor.model != "sts3215" or motor.id != JOINTS[name] or bus.resolution(motor.model) != TURN:
                raise error
            self.offsets[name] = TURN if value >= TURN else -TURN
        if not self.offsets:
            raise error
        preview = self.planned(raw)
        guard._check_position_ranges(bus, preview, follower=self.follower)
        self._check_support(bus)
        time.sleep(0.22)
        _stationary(raw, self.read(bus))
        detail = "，".join(f"{joint_label(n)} 实测 {raw[n]}、预计 {preview[n]}" for n in self.offsets)
        print(f"检测到{self.role}腕部跨圈。{detail}。当前只读试算，执行口令确认后在卸力状态清圈并复核。", flush=True)

    def recover(
        self,
        bus: SerialMotorsBus,
        expected: dict[str, int],
        log: MotionLog,
        *,
        before_reset: Callable[[], None] | None = None,
    ) -> None:
        """口令和场景复核通过后才可调用。只发一次 0x0A，不改偏移、限位、目标或力矩。"""
        if not self.offsets:
            return
        guard._check_calibration(bus, self.role)
        self._check_support(bus)
        first = self.read(bus)
        _stationary(expected, self.planned(first))
        time.sleep(0.22)
        before = self.read(bus)
        _stationary(first, before)
        _stationary(expected, self.planned(before))
        if not self.follower and (set(self.offsets) != {"wrist_roll"} or before_reset is None):
            raise ValueError("主臂仅支持现场确认后的 J5 清圈")
        if before_reset is not None:
            before_reset()
        ids = [bus.motors[n].id for n in self.offsets]
        log.event(
            "wrist_turn_reset", role=self.role, motor_ids=ids, before_raw=before, expected_raw=expected
        )
        # rustypot 的空字典表示全部应答。部分失败、超时均停止，不重试、不转动关节。
        errors = bus._connected_bus.reset_turn_count(ids, retries=0)
        if errors != {}:
            raise RuntimeError(f"{self.role}腕部清圈未全部确认，取消上力。{errors}")
        guard._check_calibration(bus, self.role)
        previous = self.planned(before)
        for delay in (0.05, 0.22):
            time.sleep(delay)
            try:
                actual = guard._positions(bus, follower=self.follower, torque=0)
            except guard.PositionRangeError as exc:
                raise ValueError(f"{self.role}清圈后舵机仍越界，取消上力。{exc}") from exc
            _stationary(expected, actual)
            _stationary(previous, actual)
            previous = actual
        if self.follower:
            log.event("wrist_turn_verified", follower_raw=actual)
        else:
            log.event("wrist_turn_verified", role=self.role, leader_raw=actual)
        print(f"{self.role}已清圈并复核六轴，仍未上力。{joint_values(actual)}", flush=True)
        self.offsets.clear()
