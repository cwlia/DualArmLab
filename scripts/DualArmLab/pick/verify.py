"""验抓用连续反馈与抬升过程的视觉证据。电流仅经原 J6 控制器判定接触。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from ..hover_trial import TABLE_Z
from ..hover_vision import candidates
from .plan import PICK_Z

if TYPE_CHECKING:
    from ..vision_calibration import TopCalibration
    from .policy import Feedback, View

Grip = Literal["held", "empty"]
STABLE = 6
GRIP_MIN = 5.0
GRIP_MAX = 15.0


def grip_state(feedback: Feedback) -> Grip | None:
    """只描述 J6 当前反馈。是否抓起物体还要在抬升后验证。"""
    opening = feedback.state[5]
    if feedback.contact:
        return "held" if GRIP_MIN <= opening <= GRIP_MAX else None
    return "empty" if opening <= 2 else None


@dataclass(frozen=True)
class Evidence:
    centre: np.ndarray
    view: View


class GripJudge:
    """一次尝试一个判定器。只在降到物体、夹取、直抬且稳定之后移交。"""

    def __init__(self) -> None:
        self.low = False
        self.touched = False
        self.contact_opening: float | None = None
        self.stable: deque[np.ndarray] = deque(maxlen=STABLE)
        self.images: list[Evidence] = []
        self.last_stamp = 0

    def observe(self, feedback: Feedback, centre: np.ndarray, view: View) -> Grip | None:
        opening = feedback.state[5]
        height = centre[2] - TABLE_Z
        if height <= 24:
            self.low = True
        if feedback.contact:
            if not self.low or (not self.touched and height > 30):
                raise ValueError("尚未下降到抓取区就触发 J6 接触")
            if not self.touched:
                self.contact_opening = opening
            self.touched = True
        if self.touched and (not feedback.contact or abs(opening - self.contact_opening) > 2):
            raise ValueError("接触后开度突变或夹持消失，疑似滑落")
        if not self.low:
            return None
        if (
            self.touched
            and view.top_ns > self.last_stamp
            and (not self.images or height - (self.images[-1].centre[2] - TABLE_Z) >= 12)
        ):
            self.images.append(Evidence(centre.copy(), view))
            self.last_stamp = view.top_ns
        grip = grip_state(feedback)
        if grip is None or not 76 <= height <= 125:
            self.stable.clear()
            return None
        self.stable.append(np.r_[centre, opening])
        if len(self.stable) < STABLE:
            return None
        spread = np.ptp(self.stable, axis=0)
        if max(spread[:3]) > 3 or spread[3] > 1:
            return None
        return grip


def _wrist_block(image: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """找腕摄中可独立分辨的深色紧凑轮廓。画面裁断时不给出自动通过结论。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours((gray < 55).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks = []
    for p in contours:
        x, y, w, h = cv2.boundingRect(p)
        area = cv2.contourArea(p)
        if x < 2 or y < 2 or x + w >= 638 or y + h >= 478 or not 1600 <= area <= 150000:
            continue
        (cx, cy), (a, b), _ = cv2.minAreaRect(p)
        if min(a, b) >= 0.65 * max(a, b) and area >= 0.8 * a * b:
            blocks.append((np.array([cx, cy]), area))
    return blocks


def visual_lift(camera: TopCalibration, samples: list[Evidence]) -> bool:
    """验证随爪上移。要求主摄位置与尺度随高度改变，且同一腕摄轮廓不远离指爪。"""
    valid = []
    previous = (0, 0)
    for sample in samples:
        view = sample.view
        if view.top_ns <= previous[0] or view.wrist_ns <= previous[1]:
            continue
        previous = (view.top_ns, view.wrist_ns)
        bottom = max(0.0, sample.centre[2] - PICK_Z)
        bgr = cv2.cvtColor(view.top, cv2.COLOR_RGB2BGR)
        blocks = [
            c
            for c in candidates(camera, bgr, bottom_mm=bottom)
            if np.linalg.norm(c.top_mm[:2] - sample.centre[:2]) < 12
        ]
        wrist = _wrist_block(view.wrist)
        if len(blocks) == len(wrist) == 1:
            valid.append((bottom, blocks[0], *wrist[0]))
    if len(valid) < 3 or valid[-1][0] - valid[0][0] < 32 or valid[-1][0] < samples[-1].centre[2] - PICK_Z - 5:
        return False
    _, first, point, area = valid[0]
    if any(np.linalg.norm(point - p) > 18 or abs(a / area - 1) > 0.25 for _, _, p, a in valid[1:]):
        return False
    # 俯视接近光轴时几乎无视差，单靠目标消失不能认定随爪离桌。
    return bool(np.linalg.norm(valid[-1][1].pixel - first.pixel) >= 6 and valid[-1][0] >= 50)


def wrist_consistent(reference: np.ndarray, image: np.ndarray) -> bool:
    """J6 接触锁存后即使物体掉落，电机也可能停在减压位置。搬运时另查视觉。"""
    initial, current = _wrist_block(reference), _wrist_block(image)
    if len(initial) != 1 or len(current) != 1:
        return False
    (p, a), (q, b) = initial[0], current[0]
    return bool(np.linalg.norm(p - q) <= 24 and 0.65 <= b / a <= 1.35)


def check_hold(obs: Feedback, opening: float) -> None:
    if not obs.contact or abs(obs.state[5] - opening) > 2:
        raise ValueError("持物过程中夹持状态异常，停止横移与放置")
