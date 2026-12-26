"""单一抓放流程。几何替身和 ACT 只在 S 至 H 期间提供请求，验收依据均为反馈。"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .. import s_handoff
from ..hover_trial import TABLE_Z, TRIAL_GAP_MM
from ..hover_vision import SIDE_MM
from ..interface import FPS, action_request
from .aligned import AlignedDriver
from .hover_loop import TOLERANCE_MM, refine
from .orientation import YAW_AT_S, GraspWindow, edge_error
from .plan import MIN_GAP, PICK_Z, Path, Planner, Route, Until, _jaw, check_drop_height
from .policy import ACT, settle_offset
from .scene import Scene, detect_rim, distance, match
from .validation import SlotScene, ValidationScene
from .verify import GripJudge, check_hold, visual_lift, wrist_consistent

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..hover_vision import Cube
    from ..vision_calibration import TopCalibration
    from .policy import Driver, Feedback, View


# 松爪按实测投影判断。20 mm 方块的半对角线约 14.1 mm，保留原来的框边余量。
RIM_MARGIN_MM = 19.0
OCCUPIED_GAP_MM = 28.0
RELEASE_HEIGHT_MM = (8.0, 2 * SIDE_MM)


class Station(Protocol):
    """控制端负责采样、节拍、唯一写入、异常保持和日志。"""

    feedback: Feedback
    camera: TopCalibration

    def view(self) -> View: ...
    def scan(self, until: Until) -> Scene: ...
    def tick(self, phase: str, q: np.ndarray, raw: np.ndarray | None = None) -> None: ...
    def compute[T](self, job: Callable[[], T]) -> T: ...
    def event(self, name: str, **values: object) -> None: ...
    def confirm_grip(self) -> bool: ...


@dataclass(frozen=True)
class Options:
    until: Until = "place"
    blocks: int = 1
    retries: int = 0
    seconds: int = 25
    refine_s: bool = False
    act_slots: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.blocks <= 4 or self.retries not in (0, 1) or not 1 <= self.seconds <= 60:
            raise ValueError("支持 1–4 块、0 或 1 次补抓、1–60 秒抓取时间")
        if self.act_slots and (not self.refine_s or self.until != "place" or self.retries):
            raise ValueError("ACT 空位取放需要闭环 S、装盒模式且不能补抓")
        if self.refine_s and not self.act_slots and (self.blocks != 1 or self.retries):
            raise ValueError("S 纠偏仅支持单块悬停或单次 ACT 抓放，不补抓")
        if self.until not in ("hover", "grasp", "place"):
            raise ValueError("未知任务终点")
        if (self.until != "place" and self.blocks > 1) or (self.until == "hover" and self.retries):
            raise ValueError("多块任务需要 place，悬停不支持重试")

    @property
    def refined_grasp(self) -> bool:
        return self.refine_s and self.until in ("grasp", "place")

    def check_driver(self, driver: Driver, planner: Planner) -> None:
        if self.refined_grasp and (
            not isinstance(driver, AlignedDriver) or driver.arm is not planner.arm or driver.active
        ):
            raise ValueError("闭环抓取需要已绑定本机且尚未接管的增量 ACT")
        if self.act_slots and ("frame_shift_mm" in driver.spec or "controller_table_mm" in driver.spec):
            raise ValueError("空位取放要求原版 0704 模型")


@dataclass
class Counts:
    attempts: int = 0
    first_grasps: int = 0
    grasps: int = 0
    placed: int = 0
    retries: int = 0


def retry_target(old: Scene, new: Scene, target: Cube) -> Cube:
    """允许原块被轻推。其它块不动，候选唯一，绝不重排后误抓邻块。"""
    old.check_rim(new)
    if not isinstance(old, ValidationScene):
        match(old.inside, new.inside, 4)
    options = [c for c in new.outside if distance(c, target) <= 20]
    if len(options) != 1:
        raise ValueError("补抓目标不唯一或已移动过远")
    match([c for c in old.outside if c is not target], [c for c in new.outside if c is not options[0]], 4)
    return options[0]


@dataclass
class _J3Tracking:
    """仅在闭环 S 后的低位换向阶段，给增量 ACT 加有界的单向跟随修正。"""

    applied_deg: float = 0.0
    consecutive: int = 0
    stamp: int = 0

    def reference(self, command: np.ndarray) -> np.ndarray:
        # 从已接受命令中去掉上次的跟随修正，避免下一次增量 IK 吸收它并带偏其它关节。
        nominal = command.copy()
        nominal[2] += self.applied_deg
        return nominal

    def correct(self, task: Task, raw: np.ndarray, scene: Scene, target: Cube) -> np.ndarray:
        # 原始动作、沿用既有补偿的动作、新增补偿的动作都必须通过同一套保护。
        request = task._request(raw, scene, target)
        if self.applied_deg:
            shifted = raw.copy()
            shifted[2] -= self.applied_deg
            request = task._request(shifted, scene, target)
        fb = task.io.feedback
        if fb.state_ns <= self.stamp:
            raise ValueError("ACT 抓取 J3 纠偏反馈未更新")
        self.stamp = fb.state_ns
        actual = fb.state
        arm = task.planner.arm
        tips = arm.forward(actual)
        low = float(tips[:, 2].min())
        # 只跟踪上一帧的标称角。标定角只在运动学中使用。
        reference = float(self.reference(task.command)[2])
        error = float(actual[2]) - reference
        if low > PICK_Z or error <= 0.25 or request[2] > task.command[2]:
            self.consecutive = 0
            return request
        self.consecutive += 1
        if self.consecutive < 2:
            return request
        step = min(0.15, 0.25 * error, 3.0 - self.applied_deg)
        candidate = request.copy()
        candidate[2] -= step
        if actual[2] - candidate[2] > 6.0:
            raise ValueError("ACT 抓取 J3 纠偏跟随差过大，停止追加动作")
        if step <= 1e-9:
            return request
        # 分别以实测姿态和本帧请求检查修正方向，不能靠压低任何一指来跟随。
        observed = actual.copy()
        observed[2] -= step
        geometry = request.copy()
        geometry[5] = actual[5]
        corrected = geometry.copy()
        corrected[2] -= step
        nominal = arm.forward(geometry)
        if (
            low >= nominal[:, 2].min()
            or np.any(arm.forward(observed)[:, 2] <= tips[:, 2])
            or np.any(arm.forward(corrected)[:, 2] <= nominal[:, 2])
        ):
            return request
        # 原始请求及反馈已过检查。修正后再走相同检查，速度余量不足时保留原动作。
        accepted = task._request(candidate, scene, target)
        if not np.allclose(accepted, candidate, rtol=0, atol=1e-9):
            return request
        self.applied_deg += step
        task.io.event(
            "J3_refine",
            reference_deg=reference,
            error_deg=error,
            low_mm=low - TABLE_Z,
            step_deg=-step,
            total_deg=-self.applied_deg,
            command_deg=float(accepted[2]),
        )
        return accepted


class Task:
    """从预检路线开始，一次任务只用一套执行器和一份 J6 接触状态。"""

    def __init__(self, io: Station, planner: Planner, driver: Driver, options: Options) -> None:
        options.check_driver(driver, planner)
        self.io = io
        self.planner = planner
        self.driver = driver
        self.options = options
        self.counts = Counts()
        self.command = io.feedback.state.copy()
        self.held: float | None = None
        self.wrist_reference: np.ndarray | None = None
        self.misses = 0
        self.wrist_ns = 0
        self.release_xy: np.ndarray | None = None

    def centre(self) -> np.ndarray:
        return self.planner.arm.forward(self.io.feedback.state).mean(axis=0)

    def _tick(self, phase: str, q: np.ndarray, raw: np.ndarray | None = None) -> None:
        if self.held is not None:
            check_hold(self.io.feedback, self.held)
            view = self.io.view()
            if self.wrist_reference is not None and view.wrist_ns > self.wrist_ns:
                self.wrist_ns = view.wrist_ns
                self.misses = 0 if wrist_consistent(self.wrist_reference, view.wrist) else self.misses + 1
                if self.misses >= 3:
                    raise ValueError("腕摄连续三帧失去持物证据，停止搬运")
            q = q.copy()
            q[5] = 0.0
        self.io.tick(phase, q, raw)
        self.command = q.copy()
        if self.held is not None:
            check_hold(self.io.feedback, self.held)

    def _follow(self, paths: list[Path], scene: Scene, slot: np.ndarray | None = None) -> None:
        for path in paths:
            if path.held and self.held is None:
                raise ValueError("搬运前没有验抓通过的记录")
            if path.phase == "R":
                self._allow_release(scene, slot)
                self.held = None
                self.wrist_reference = None
            self.io.event("phase", phase=path.phase, frames=len(path.q))
            guard_drop = isinstance(scene, SlotScene) and path.phase == "lower"
            if guard_drop:
                check_drop_height(self.planner.arm.forward(self.io.feedback.state), scene)
            for q in path.q:
                self._tick(path.phase, q)
                if guard_drop:
                    check_drop_height(self.planner.arm.forward(self.io.feedback.state), scene)
            # 保留最后的请求，等反馈稳定再转入下一阶段。
            for _ in range(FPS // 3):
                self._tick(path.phase, path.end)
                if guard_drop:
                    check_drop_height(self.planner.arm.forward(self.io.feedback.state), scene)
            if path.phase in ("R", "open") and (
                self.io.feedback.contact or abs(self.io.feedback.state[5] - self.planner.opening) > 2
            ):
                raise ValueError("实际开度未到达张爪目标")
            if path.phase == "B" and self.centre()[2] < TABLE_Z + 75:
                raise ValueError("框上方实际高度不足，取消下降")

    def _allow_release(self, scene: Scene, slot: np.ndarray | None) -> None:
        if self.held is None or scene.rim is None or slot is None:
            raise ValueError("未确认持物或框内释放位置")
        check_hold(self.io.feedback, self.held)
        if self.wrist_reference is not None and not wrist_consistent(
            self.wrist_reference, self.io.view().wrist
        ):
            raise ValueError("释放前腕摄未见持物，保持夹持待核对")
        actual = self.centre()
        edge = scene.rim.clearance(actual)
        height = float(actual[2] - TABLE_Z - scene.rim.height_mm)
        nearest = min((float(np.linalg.norm(actual[:2] - c.top_mm[:2])) for c in scene.inside), default=None)
        # slot 用于引导和复盘。下降后负载改变，允许落到同一框内的其它空位。
        metrics = {
            "actual_mm": actual.tolist(),
            "slot_error_mm": float(np.linalg.norm(actual[:2] - slot)),
            "rim_margin_mm": edge,
            "above_rim_mm": height,
            "nearest_inside_mm": nearest,
        }
        low, high = RELEASE_HEIGHT_MM
        reasons = []
        if edge < RIM_MARGIN_MM:
            reasons.append(f"距框边 {edge:.1f} mm，要求框内至少 {RIM_MARGIN_MM:g} mm")
        if not isinstance(scene, ValidationScene) and nearest is not None and nearest < OCCUPIED_GAP_MM:
            reasons.append(f"距框内已有块中心 {nearest:.1f} mm，要求至少 {OCCUPIED_GAP_MM:g} mm")
        if not low <= height <= high:
            reasons.append(f"高于框沿 {height:.1f} mm，允许 {low:g}–{high:g} mm")
        if isinstance(scene, SlotScene):
            if not scene.safe_slot(actual, release=True):
                reasons.append("实测落点缺少可信空位或距框边过近")
            try:
                check_drop_height(self.planner.arm.forward(self.io.feedback.state), scene)
            except ValueError as exc:
                reasons.append(str(exc))
        if reasons:
            detail = "、".join(reasons)
            self.io.event("release_blocked", **metrics, detail=detail)
            raise ValueError(f"未进入释放区，{detail}，保持夹持")
        self.release_xy = actual[:2].copy()
        self.io.event("release_authorized", **metrics)

    def _request(self, q: np.ndarray, scene: Scene, target: Cube) -> np.ndarray:
        """模型的原始请求和经限速的控制请求分别记录。禁止模型接管放置。"""
        action_request(q.tolist())
        arm = self.planner.arm
        if np.max(abs(q[:5] - self.command[:5])) > 15:
            raise ValueError("抓取关节请求跳变超过跟随范围")
        geometry = q.copy()
        if self.io.feedback.contact:
            if q[5] > self.io.feedback.state[5] + 1:
                raise ValueError("尚未交还控制权就请求松爪")
            q = q.copy()
            q[5] = 0
            geometry[5] = self.io.feedback.state[5]
        for source, state in (("待发指令", geometry), ("关节反馈", self.io.feedback.state)):
            try:
                points = arm.forward(state)
            except ValueError as exc:
                raise ValueError(f"抓取{source}未通过检查，{exc}") from exc
            centre = points.mean(axis=0)
            if np.linalg.norm(centre[:2] - target.top_mm[:2]) > MIN_GAP / 2 + 5:
                raise ValueError("抓取偏离本轮锁定目标")
            if points[:, 2].min() < TABLE_Z + 3 or centre[2] > TABLE_Z + 135:
                raise ValueError("抓取段超出桌面净空或交接高度")
            if points[:, 2].min() < TABLE_Z + 55:
                if any(scene.rim_clearance(p) > -15 for p in points):
                    raise ValueError("抓取接近框沿")
                if any(
                    np.linalg.norm(points[:, :2] - b.top_mm[:2], axis=1).min() < 22
                    for b in scene.outside
                    if b is not target
                ):
                    raise ValueError("抓取可能触及邻块")
        # 限制关节与指尖速度。接触时 J6 请求继续闭合，但几何始终按实测开度。
        cap = np.array([arm.speed_deg_s / FPS] * 5 + [2.5])
        step = np.clip(q - self.command, -cap, cap)
        start = self.command.copy()
        end = start + step
        if self.io.feedback.contact:
            start[5] = end[5] = self.io.feedback.state[5]
        travel = np.linalg.norm((arm.forward(end) - arm.forward(start)).mean(axis=0))
        if travel > arm.speed_mm_s / FPS:
            step *= arm.speed_mm_s / (FPS * travel)
        return self.command + step

    def _check_alignment(self, target: Cube, request: np.ndarray) -> bool:
        """进入物体高度前检查实测水平误差，闭合前核对两指的真实反馈几何。"""
        points = self.planner.arm.forward(self.io.feedback.state)
        centre = points.mean(axis=0)
        xy = float(np.linalg.norm(centre[:2] - target.top_mm[:2]))
        if points[:, 2].min() < TABLE_Z + 35 and xy > 8:
            raise ValueError(f"实测指尖中点距方块 {xy:.1f} mm，取消继续下降")
        if request[5] >= self.planner.opening - 0.2:
            return False
        z = float(centre[2] - PICK_Z)
        if xy > 6 or abs(z) > 5 or points[:, 2].min() < TABLE_Z + 3:
            raise ValueError(f"闭爪前反馈未对中，水平误差 {xy:.1f} mm，高度差 {z:+.1f} mm")
        self.io.event("G", centre_mm=centre.tolist(), xy_error_mm=xy, z_error_mm=z)
        return True

    def _check_refined_start(self, target: Cube) -> None:
        # 保存 S 图像、重置模型和等待首次推理时，反馈可能已变化。
        fb = self.io.feedback
        delta = self.centre() - target.top_mm
        if self.options.act_slots and abs(edge_error(self.planner.arm.forward(fb.state), target)) > YAW_AT_S:
            raise ValueError("S 点实测对边偏差过大，禁止 ACT 接管")
        error = float(np.linalg.norm(delta - [0, 0, TRIAL_GAP_MM]))
        if not np.isfinite(error) or error > TOLERANCE_MM or not s_handoff.accepts(
            delta[2], np.linalg.norm(delta[:2]), fb.state[5],
            contact=fb.contact, target_opening=self.planner.opening,
        ):
            raise ValueError("ACT 首次动作前 S 反馈已偏离，停止接管")

    def _grasp(self, scene: Scene, route: Route) -> bool:
        waiting_first = self.options.refined_grasp
        tracking = _J3Tracking() if waiting_first else None
        if waiting_first:
            self._check_refined_start(route.target)
        window = GraspWindow(route.target, TABLE_Z) if self.options.act_slots else None
        judge = GripJudge()
        self.counts.attempts += 1
        self.io.event("takeover", driver=self.driver.name, attempt=self.counts.attempts)
        self.io.compute(partial(self.driver.start, route))
        deadline = time.monotonic() + self.options.seconds
        result = None
        closing = False
        try:
            if window is not None:
                self.driver.window = window
            for _ in range(self.options.seconds * FPS):
                if time.monotonic() >= deadline:
                    break
                if waiting_first:
                    self._check_refined_start(route.target)
                feedback = self.io.feedback
                view = self.io.view()
                result = judge.observe(feedback, self.centre(), view)
                if result is not None:
                    break
                if isinstance(self.driver, ACT):
                    previous = tracking.reference(self.command) if tracking else self.command.copy()
                    raw = self.driver.step(feedback, view, previous=previous)
                else:
                    raw = self.driver.step(feedback, view)
                if raw is not None:
                    waiting_first = False
                if raw is not None and isinstance(self.driver, ACT) and self.driver.last_input:
                    details = self.driver.last_input.copy()
                    if tracking:
                        details.update(
                            previous_accepted=self.command.tolist(), j3_trim_deg=-tracking.applied_deg
                        )
                    self.io.event("prediction", **details, action=raw.tolist())
                if tracking is not None and raw is not None:
                    request = tracking.correct(self, raw, scene, route.target)
                else:
                    request = self._request(self.command if raw is None else raw, scene, route.target)
                if window and not closing and window.closing:
                    points = self.planner.arm.forward(feedback.state)
                    self.io.event("G", low_mm=float(points[:, 2].min() - TABLE_Z),
                                  centre_mm=points.mean(axis=0).tolist(),
                                  yaw_error_deg=edge_error(points, route.target), blocked=window.blocked)
                    closing = True
                if not closing and self.driver.name == "scripted":
                    closing = self._check_alignment(route.target, request)
                self._tick("pick", request, raw)
        finally:
            if window is not None:
                self.driver.window = None
            self.io.compute(self.driver.stop)
            if window is not None:
                self.io.event("grasp_window", blocked=window.blocked, braking=window.braking, closing=window.closing)
        if result is None:
            raise ValueError("抓取超时，未确认抬稳")
        self.io.event(
            "handoff",
            result=result,
            opening=float(self.io.feedback.state[5]),
            centre_mm=self.centre().tolist(),
        )
        if result == "empty":
            return False
        self.held = float(self.io.feedback.state[5])
        visual = self.io.compute(lambda: visual_lift(self.io.camera, judge.images))
        # 抬升样本按高度抽取，最后一张可能早于 H。即使这一轮只到 H，也要核对当下的夹爪。
        check_hold(self.io.feedback, self.held)
        current = self.io.view()
        visual = visual and wrist_consistent(judge.images[-1].view.wrist, current.wrist)
        if not visual:
            if not self.io.confirm_grip():
                raise ValueError("视觉证据不足或持物未确认，禁止横移")
            current = self.io.view()
            check_hold(self.io.feedback, self.held)
        self.wrist_reference = current.wrist if visual else None
        self.wrist_ns = current.wrist_ns
        self.misses = 0
        self.counts.grasps += 1
        self.io.event("verified", source="vision_j6" if visual else "operator_j6", samples=len(judge.images))
        return True

    def _recover(self, scene: Scene, target: Cube) -> list[Path]:
        opened = Path("open", _jaw(self.command, self.planner.opening))
        recovery = [opened, self.planner.home(opened.end, target)]
        self.planner.check(recovery, scene, target)
        return recovery

    def _attempt(self, scene: Scene, route: Route) -> tuple[Scene, Route]:
        for retry in range(self.options.retries + 1):
            self.io.event("target", cube_mm=route.target.top_mm.tolist(), retry=retry, score=route.score)
            if self.options.act_slots:
                self.io.event(
                    "slot", number=self.counts.attempts + 1, slot_mm=route.slot.tolist(),
                    turn_frames=route.turn_frames, yaw_deg=route.target.yaw_deg,
                    cube_mm=route.target.top_mm.tolist(), count_reliable=scene.count_reliable,
                    inside=len(scene.inside), outside=len(scene.outside),
                )
            self._follow(route.approach, scene)
            if self.options.refine_s:
                refine(self, scene, route.target)
            actual = self.centre()
            delta = actual - route.target.top_mm
            if not s_handoff.accepts(
                delta[2],
                np.linalg.norm(delta[:2]),
                self.io.feedback.state[5],
                contact=self.io.feedback.contact,
                target_opening=self.planner.opening,
            ):
                raise ValueError("悬停反馈未满足接手条件")
            orientation = {}
            if self.options.act_slots:
                self._check_refined_start(route.target)
                tips = self.planner.arm.forward(self.io.feedback.state)
                orientation = dict(yaw_deg=route.target.yaw_deg, yaw_error_deg=edge_error(tips, route.target))
            self.io.event(
                "S", **orientation,
                actual_mm=actual.tolist(),
                opening=float(self.io.feedback.state[5]),
                relative_to_top_mm=delta.tolist(),
                xy_error_mm=float(np.linalg.norm(delta[:2])),
            )
            if self.options.until == "hover":
                return scene, route
            if self._grasp(scene, route):
                if not retry:
                    self.counts.first_grasps += 1
                return scene, route
            if retry >= self.options.retries:
                raise ValueError("确认空抓，未启用补抓或已达本轮上限")
            # 只有确认空爪且已抬稳，才张爪回观察位。重拍后重新计算 S。
            recovery = self.io.compute(partial(self._recover, scene, route.target))
            self._follow(recovery, scene)
            fresh = self.io.scan(self.options.until)
            if self.options.until != "place":
                scene, fresh = scene.share_obstacle(fresh)
            if isinstance(scene, ValidationScene):
                if not isinstance(fresh, ValidationScene):
                    raise ValueError("补抓场景模式不符")
                fresh = fresh.remember(scene)
            locked = retry_target(scene, fresh, route.target)
            self.counts.retries += 1
            scene, route = self._replan(fresh, locked)
        raise RuntimeError("无有效尝试")

    def _replan(self, scene: Scene, target: Cube | None = None) -> tuple[Scene, Route]:
        route = self.io.compute(
            lambda: self.planner.choose(self.command, scene, self.options.until, locked=target)
        )
        fresh = self.io.scan(self.options.until)
        checked = self.io.compute(partial(self.planner.recheck, scene, fresh, route, self.options.until))
        return checked, route

    def _place(self, scene: Scene, route: Route) -> None:
        """在框上方根据静止反馈对准，按修正后完整路线再检查下降和撤离。"""
        if route.slot is None or self.held is None:
            raise ValueError("缺少框位或夹持反馈")
        # H 的实际几何用于规划。保留当前保持命令和反馈之差，首帧不跳变。
        pose = self.io.feedback.state.copy()
        offset = np.r_[self.command[:5] - pose[:5], 0.0]
        if np.max(abs(offset)) > 8:
            raise ValueError("H 反馈离当前保持指令过远，保持夹持待核对")
        plan = self.io.compute(partial(self.planner.transfer, pose, offset, scene, route))
        self.io.event(
            "drop_plan",
            preview_xy_mm=route.slot.tolist(),
            slot_xy_mm=plan.slot.tolist(),
            alternate=bool(np.linalg.norm(plan.slot - route.slot) > 5),
        )
        carry = plan.reference[0]
        initial_offset = offset.copy()
        self._follow(plan.commands[:1], scene)
        for _ in range(3 * FPS):
            change = settle_offset(offset, carry.end, self.io.feedback.state)
            if np.array_equal(change, offset):
                break
            offset = change
            corrected = carry.end + offset
            tips = self.planner.arm.forward(corrected)
            if (
                min(tips[:, 2]) < TABLE_Z + 75
                or min(self.planner.arm.forward(self.io.feedback.state)[:, 2]) < TABLE_Z + 65
            ):
                raise ValueError("框上方对中时指尖高度不足")
            self._tick("B", corrected)
        for _ in range(FPS // 3):
            self._tick("B", carry.end + offset)
        actual = self.centre()
        if np.linalg.norm(actual[:2] - plan.slot) > 8 or actual[2] < TABLE_Z + 80:
            raise ValueError("框上方对中未通过，保持夹持，取消下降")
        rest = plan.commands[1:]
        if not np.array_equal(initial_offset, offset):
            rest = self.io.compute(
                partial(self.planner.correct_drop, plan.reference[1:], offset, scene, route.target)
            )
        self.io.event("aligned", actual_mm=actual.tolist(), offset=offset.tolist())
        self._follow(rest, scene, plan.slot)

    def run(self, scene: Scene, first: Route) -> Counts:
        route = first
        if self.options.act_slots != (type(scene) is SlotScene):
            raise ValueError("任务与 ACT 空位场景模式不一致")
        if isinstance(scene, ValidationScene) and (
            self.driver.name != "scripted" or self.options.until != "place"
        ):
            raise ValueError("验证场景仅限脚本装盒")
        if self.options.blocks > len(scene.outside):
            raise ValueError("要求数量大于已确认的框外方块数")
        for index in range(self.options.blocks):
            if index:
                scene, route = self._replan(scene)
            if self.options.act_slots:
                if route.slot is None or type(scene) is not SlotScene:
                    raise ValueError("ACT 空位取放缺少可信的预定落点")
            scene, route = self._attempt(scene, route)
            if self.options.until != "place":
                break
            # H 后重新拟合四条框边，不沿用抓取前的静态框坐标盲移。
            if scene.rim is None or route.slot is None or self.held is None:
                raise ValueError("没有持物或框位信息，禁止启动搬运")
            view = self.io.view()
            if isinstance(scene, ValidationScene):
                from .validation_rim import detect

                rim = self.io.compute(
                    partial(detect, self.io.camera, view.top[:, :, ::-1], scene.rim.height_mm, scene.rim)
                )
            else:
                rim = self.io.compute(
                    partial(
                        detect_rim,
                        self.io.camera,
                        view.top[:, :, ::-1],
                        scene.rim.height_mm,
                        scene.rim.pixels,
                    )
                )
            if rim is None:
                raise ValueError("H 位无法复核盒口，保持夹持")
            scene.rim.check(rim)
            if isinstance(scene, SlotScene):
                from .free_area import measure

                area = self.io.compute(partial(measure, self.io.camera, [view.top[:, :, ::-1]], [rim]))
                scene = replace(scene, extra_rims=scene.rims, areas=(area, *scene.areas))
            self.release_xy = None
            self._place(replace(scene, rim=rim), route)
            for _ in range(FPS):
                self._tick("observe", self.command)
            fresh = self.io.scan(self.options.until)
            if isinstance(scene, SlotScene):
                if type(fresh) is not type(scene) or self.release_xy is None:
                    raise ValueError("缺少空位复拍或释放位置")
                fresh, block = scene.after_release(fresh, route.target, self.release_xy)
                if block is None:
                    self.io.event(
                        "placement_unverified", number=index + 1, release_xy_mm=self.release_xy.tolist()
                    )
                    scene = fresh
                    continue
            else:
                block = scene.after_place(fresh, route.target)
            self.counts.placed += 1
            self.io.event("placed", number=self.counts.placed, cube_mm=block.top_mm.tolist())
            scene = fresh
        return self.counts
