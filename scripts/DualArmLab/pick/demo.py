"""确定性离线工位。用 URDF、合成双摄和受阻 J6 跑真实调度，不连接电机，不代表真机精度。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..gripper import GripperController
from ..hover_trial import TABLE_Z, JawFK, ServoArm
from ..hover_vision import FRAMES, SIDE_MM
from ..interface import FPS
from ..vision_calibration import Intrinsics, TopCalibration
from .plan import GRIP, PICK_Z, Planner
from .policy import Feedback, View
from .scene import Scene, observe

if TYPE_CHECKING:
    from collections.abc import Callable

    from .plan import Until


class DemoFK(JawFK):
    """仅用于虚拟工位的 J6 角行程。"""

    jaw_travel_deg = 128.0


def projection(camera: TopCalibration, points: np.ndarray) -> np.ndarray:
    """底座毫米坐标投影到主摄原图。"""
    k = camera.intrinsics
    inverse = np.linalg.inv(camera.t_base_camera)
    return cv2.projectPoints(
        np.asarray(points, dtype=float).reshape(-1, 3),
        cv2.Rodrigues(inverse[:3, :3])[0],
        inverse[:3, 3] * 1000,
        k.matrix,
        k.distortion,
    )[0].reshape(-1, 2)


def demo_camera() -> TopCalibration:
    k = Intrinsics(
        "demo", "top", "synthetic", np.array([[560.0, 0, 320], [0, 560, 240], [0, 0, 1]]), np.zeros(5)
    )
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[:3, 3] = [0.245, -0.044, 0.450 + TABLE_Z / 1000]
    return TopCalibration(k, transform, np.array([0.0, 0.0, 1.0]), TABLE_Z / 1000, None)


def render(camera: TopCalibration, blocks: list[np.ndarray], box: np.ndarray) -> np.ndarray:
    """渲染桌面和黑块的八角点轮廓。高度假设与真实主摄算法一致。"""
    view = np.full((480, 640, 3), 170, np.uint8)
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    rim = np.column_stack([square * [52, 39] + box, np.full(4, TABLE_Z + 42)])
    cv2.polylines(view, [np.rint(projection(camera, rim)).astype(np.int32)], True, (234, 234, 234), 3)
    for block in blocks:
        xyz = np.column_stack([np.tile(square * SIDE_MM / 2, (2, 1)), np.repeat([0, SIDE_MM], 4)]) + block
        hull = cv2.convexHull(np.rint(projection(camera, xyz)).astype(np.int32))
        cv2.fillConvexPoly(view, hull, (21, 21, 21))
    return view


class Demo:
    """模拟位置跟随、接触反馈、目标移动和框内占用。只在虚拟闭合碰到物体时附着。"""

    def __init__(
        self, count: int, scenario: str = "success", opening: float = 20.0, speed: float = 1.0
    ) -> None:
        self.validating = False
        self.camera = demo_camera()
        self.arm = ServoArm(DemoFK(), 0, speed)
        self.planner = Planner(self.arm, np.array([3.0, -84.0, 87.0, -80.0, -86.0, 0.0]), opening)
        self.box = np.array([230.0, -131.0])
        self.blocks = [
            np.array([x, y, TABLE_Z]) for x, y in [(227, -19), (292, -12), (201, 53), (268, 57)][:count]
        ]
        self.feedback = Feedback(self.planner.ready.copy(), 1, False)
        self.events: list[dict] = []
        self.scenario = scenario
        self.items = 0
        self.held: int | None = None
        self.jaw = GripperController(0, 1000, pick=True)
        self.last_raw = 0
        self.obscured = False

    def event(self, name: str, **values: object) -> None:
        self.events.append({"event": name, **values})
        if name == "takeover":
            self.items += 1

    def compute[T](self, job: Callable[[], T]) -> T:
        return job()

    def view(self) -> View:
        top = render(self.camera, self.blocks, self.box)
        wrist = np.full_like(top, 165)
        if self.held is not None and self.scenario != "occluded":
            cv2.rectangle(wrist, (242, 167), (367, 287), (24, 24, 24), -1)
        stamp = self.feedback.state_ns
        return View(top, wrist, stamp, stamp)

    def scan(self, until: Until = "place") -> Scene:
        return observe(
            self.camera, [self.view().top for _ in range(FRAMES)], 42, until=until, validation=self.validating
        )

    def confirm_grip(self) -> bool:
        # 离线模拟不接受人工绕过，缺证据的用例应当失败。
        return False

    def tick(self, phase: str, q: np.ndarray, raw: np.ndarray | None = None) -> None:
        state = q.copy()
        actual = round(self.feedback.state[5] * 10)
        request = round(q[5] * 10)
        # 每条请求两次反馈，与现场相同的 J6 接触/减压算法。
        for _ in range(2):
            # 用本机低电流样本模拟受阻，减小目标偏差后反馈随之回落。
            gap = max(0, actual - self.last_raw) if self.held is not None else 0
            pressure = min(1.0, gap / 30)
            goal = self.jaw.command(
                request=request,
                previous=self.last_raw,
                position=actual,
                current=round(70 * pressure),
                load=round(-167 * pressure),
            )
            self.last_raw = int(
                np.clip(goal, max(actual, self.last_raw) - 30, min(actual, self.last_raw) + 30)
            )
            if self.jaw.state == "闭合受阻":
                raise ValueError("J6 闭合受阻，无法确认接触")
            actual = self.last_raw
            if self.held is None and phase == "pick" and actual <= 10 * GRIP:
                grasp = self.arm.forward(np.r_[state[:5], GRIP]).mean(axis=0)
                if abs(grasp[2] - PICK_Z) < 4 and not (self.scenario == "empty-once" and self.items == 1):
                    for i, block in enumerate(self.blocks):
                        if np.linalg.norm(block[:2] - grasp[:2]) < 5:
                            self.held = i
                            break
            if self.held is not None:
                actual = max(actual, int(GRIP * 10))
                if self.scenario == "slip" and phase == "B":
                    self.held = None
                    actual = 0
                elif actual > GRIP * 10 + 3:
                    self.blocks[self.held][2] = TABLE_Z
                    if self.scenario == "miss":
                        self.blocks[self.held][:2] = [280, 100]
                    self.held = None
                else:
                    centre = self.arm.forward(np.r_[state[:5], GRIP]).mean(axis=0)
                    self.blocks[self.held] = centre - [0, 0, PICK_Z - TABLE_Z]
        state[5] = actual / 10
        self.feedback = Feedback(
            state, self.feedback.state_ns + round(1e9 / FPS), self.jaw.state == "夹持保持"
        )
