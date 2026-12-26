"""ACT 与几何替身共用的 S → H 接口。只有任务执行器可以写舵机。"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..hover_plan import MAX_DOWN_TILT_DEG
from ..interface import FPS, IMAGE_KEYS, IMAGE_SHAPE, action_request
from ..rollout import predict
from ..teleop_guard import MAX_SAMPLE_AGE_S
from .verify import grip_state

if TYPE_CHECKING:
    from collections.abc import Iterator

    from lerobot.inference.sync import SyncInferenceEngine

    from .plan import Route

MAX_SKEW_NS = 50_000_000
# 只给替身补偿预留 J2–J4 三轴的刻度取整余量（每轴不到 0.09°）。
_SETTLE_TILT_DEG = MAX_DOWN_TILT_DEG - 0.3


@dataclass(frozen=True)
class View:
    top: np.ndarray
    wrist: np.ndarray
    top_ns: int
    wrist_ns: int

    def _check_images(self) -> None:
        for image in (self.top, self.wrist):
            if image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
                raise ValueError("需要两路原始 RGB uint8 480×640×3")

    def ready_for_scan(self, now_ns: int) -> bool:
        """静止采图没有同周期的关节读数。两路画面都足够新时才收下主摄帧。"""
        self._check_images()
        if min(self.top_ns, self.wrist_ns) <= 0 or max(self.top_ns, self.wrist_ns) > now_ns:
            raise ValueError("双摄采图时间戳异常")
        return now_ns - min(self.top_ns, self.wrist_ns) <= MAX_SKEW_NS

    def check(self, now_ns: int, state_ns: int) -> None:
        self._check_images()
        stamps = [self.top_ns, self.wrist_ns, state_ns]
        if min(stamps) <= 0 or max(stamps) > now_ns or now_ns - min(stamps) > MAX_SAMPLE_AGE_S * 1e9:
            raise ValueError("双摄或状态数据过期")
        skew = max(stamps) - min(stamps)
        if skew > MAX_SKEW_NS:
            raise ValueError(
                f"双摄与关节采样时差 {skew / 1e6:.1f} ms，超过 {MAX_SKEW_NS / 1e6:g} ms。"
                f"距当前主摄 {(now_ns - self.top_ns) / 1e6:.1f} ms，"
                f"腕摄 {(now_ns - self.wrist_ns) / 1e6:.1f} ms，关节 {(now_ns - state_ns) / 1e6:.1f} ms"
            )


@dataclass(frozen=True)
class Feedback:
    """当前实测位置、单调时钟和本轮 J6 控制器的接触状态。"""

    state: np.ndarray
    state_ns: int
    contact: bool


class Driver(Protocol):
    """由外部执行器调用。开始、单步、退出只对应本次抓取。"""

    name: str

    def start(self, route: Route) -> None: ...
    def step(self, obs: Feedback, view: View) -> np.ndarray | None: ...
    def stop(self) -> None: ...


def settle_offset(offset: np.ndarray, desired: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """只在静止目标处使用角度反馈，避免把运动中的瞬时滞后记为偏移。J6 独立处理。"""
    error = desired[:5] - actual[:5]
    delta = np.where(abs(error) > 0.15, np.clip(0.14 * error, -0.1, 0.1), 0.0)
    # 最大只补 6°，较大的残差由下游对中与净空检查决定是否停止。
    target = np.clip(offset[:5] + delta, -6.0, 6.0)
    return np.r_[offset[:5] + np.clip(target - offset[:5], -0.1, 0.1), 0.0]


class Scripted:
    """无模型时替代 ACT，按几何轨迹提出真实六轴请求，绝不模拟验抓结果。"""

    name = "scripted"

    def start(self, route: Route) -> None:
        down, close, lift = route.pick
        self.j3_offset_deg = route.j3_offset_deg
        finish = close.end.copy()
        finish[5] = 0.0
        rows = lift.q.copy()
        rows[:, 5] = 0.0
        self.offset = np.zeros(6)
        middle = len(down.q) // 2
        # 先在悬停处闭环对正，在半程和夹取前停稳复核。运动中不累积误差。
        segments = [
            (np.repeat(down.q[:1], 3 * FPS, axis=0), True),
            (down.q[:middle], False),
            (np.repeat(down.q[middle : middle + 1], FPS, axis=0), True),
            (down.q[middle:], False),
            (np.repeat(down.end[None], FPS, axis=0), True),
            (close.q, False),
            (np.repeat(finish[None], FPS // 2, axis=0), False),
        ]
        self.frames: Iterator[tuple[np.ndarray, bool]] = (
            (q, settle) for segment, settle in segments for q in segment
        )
        lift_segments = [(rows, False), (np.repeat(rows[-1:], 2 * FPS, axis=0), True)]
        self.lift: Iterator[tuple[np.ndarray, bool]] | None = (
            (q, settle) for segment, settle in lift_segments for q in segment
        )

    def _fit_pitch(self, q: np.ndarray, candidate: np.ndarray) -> None:
        """只缩小替身的俯仰补偿。原轨迹、实测反馈和执行前的精确 FK 检查保持不变。"""
        # SO-101 的俯仰由 J2–J4 之和决定。J3 标定修正只用于估算，不写入指令。
        nominal = sum(q[1:4]) + self.j3_offset_deg - 90
        limit = max(abs(nominal), _SETTLE_TILT_DEG)
        proposed = nominal + sum(candidate[1:4])
        if abs(proposed) <= limit:
            return

        # 静止时仅缩小本帧增量，避免累计被挡住的误差。抬升等动作改变了标称俯仰，
        # 若旧补偿也放不下，则从零补偿起算。J1、J5 的对中及 J6 的开合不受影响。
        base = self.offset[1:4]
        start = nominal + sum(base)
        if abs(start) > limit:
            base = np.zeros(3)
            start = nominal
        boundary = np.copysign(limit, proposed)
        fraction = (boundary - start) / (proposed - start)
        candidate[1:4] = base + fraction * (candidate[1:4] - base)

    def step(self, obs: Feedback, view: View) -> np.ndarray:
        item = next(self.frames, None)
        if item is None and self.lift is not None:
            # 未确认接触且夹爪没合到底时，不能仅凭闭合计时结束就带着阻力抬升。
            if grip_state(obs) is None:
                raise ValueError(f"J6 开度 {obs.state[5]:.2f}%，未确认正常夹持或空爪，取消抬升")
            self.frames, self.lift = self.lift, None
            item = next(self.frames, None)
        if item is None:
            raise ValueError("替身轨迹结束，实测仍未形成稳定交接")
        q, settle = item
        candidate = settle_offset(self.offset, q, obs.state) if settle else self.offset.copy()
        self._fit_pitch(q, candidate)
        self.offset = candidate
        return q + self.offset

    def stop(self) -> None:
        self.frames = iter(())
        self.lift = None


class ACT:
    """单个在途请求。退出时立即作废旧动作，等待推理结束后才允许重置模型。"""

    name = "act"

    def __init__(self, engine: SyncInferenceEngine, worker: ThreadPoolExecutor) -> None:
        self.engine = engine
        self.worker = worker
        self.pending: Future[list[float]] | None = None
        self.active = False
        self.last_input: dict | None = None

    def start(self, route: Route) -> None:
        if self.active or self.pending is not None:
            raise RuntimeError("上次推理尚未退出")
        self.engine.reset()
        self.active = True
        self.started_ns = time.perf_counter_ns()
        self.last_pair = (self.started_ns, self.started_ns)
        self.last_input = None

    def _submit(self, frame: dict[str, np.ndarray]) -> Future[list[float]]:
        return self.worker.submit(predict, self.engine, frame)

    def _decode(self, values: list[float], obs: Feedback, previous: np.ndarray | None) -> list[float]:
        return values

    def step(
        self, obs: Feedback, view: View, *, previous: np.ndarray | None = None
    ) -> np.ndarray | None:
        if not self.active:
            raise RuntimeError("ACT 已交还控制权")
        now = time.perf_counter_ns()
        view.check(now, obs.state_ns)
        action = None
        if self.pending is not None:
            if now - self.submitted_ns > MAX_SAMPLE_AGE_S * 1e9:
                raise RuntimeError("ACT 推理结果已过期")
            if not self.pending.done():
                return None
            raw = self.pending.result()
            self.pending = None
            raw = self._decode(raw, obs, previous)
            action_request(raw)
            action = np.asarray(raw, dtype=float)
            self.last_input = {**self.in_flight, "age_ms": (now - self.submitted_ns) / 1e6}
        if view.top_ns > self.last_pair[0] and view.wrist_ns > self.last_pair[1]:
            frame = {
                "observation.state": np.array(obs.state, dtype=np.float32),
                IMAGE_KEYS[0]: view.top.copy(),
                IMAGE_KEYS[1]: view.wrist.copy(),
            }
            self.last_pair = (view.top_ns, view.wrist_ns)
            self.submitted_ns = min(obs.state_ns, *self.last_pair)
            self.in_flight = {
                "state_ns": obs.state_ns,
                "top_ns": view.top_ns,
                "wrist_ns": view.wrist_ns,
                "state": obs.state.tolist(),
            }
            self.pending = self._submit(frame)
        elif now - min(self.last_pair) > MAX_SAMPLE_AGE_S * 1e9:
            raise RuntimeError("ACT 等待新图像超时")
        return action

    def stop(self) -> None:
        self.active = False
        pending, self.pending = self.pending, None
        if pending is not None and not pending.cancel():
            # 已启动的旧推理只能被排空，返回值不得再进入控制器。
            try:
                pending.result(timeout=MAX_SAMPLE_AGE_S)
            except TimeoutError as exc:
                self.pending = pending
                raise RuntimeError("ACT 无法按时结束，禁止搬运或再次接手") from exc
        self.engine.reset()
