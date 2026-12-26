"""规划时把 J6 物理开度与接触后的闭合请求分开。坐标均为 base_link 下的 mm。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..hover_trial import TABLE_Z, TRIAL_GAP_MM
from ..hover_vision import SIDE_MM, Cube
from ..interface import FPS
from .orientation import check_yaws, turn_at_s
from .scene import MIN_GAP, Scene, match
from .validation import SlotScene

if TYPE_CHECKING:
    from ..hover_plan import Arm

Until = Literal["hover", "grasp", "place"]
S = TABLE_Z + SIDE_MM + TRIAL_GAP_MM
# 抓取区与持物横移区的最低指尖高度均由实测反馈复核。
PICK_Z = TABLE_Z + 12
TRANSFER_Z = TABLE_Z + 94
OPEN = 20.0
GRIP = 10.0


def check_drop_height(tips: np.ndarray, scene: SlotScene) -> None:
    """只做几何估算。按框沿和两层平放方块的较高者留余量，单目图像不能证明堆高。"""
    if scene.rim is None or not np.isfinite(tips).all() or not np.isfinite(scene.rim.height_mm):
        raise ValueError("验证下降缺少有效框高或指尖位置")
    ceiling = max(scene.rim.height_mm, 2 * SIDE_MM)
    # 以较低指尖再扣除抓取时的标称离桌高度，给方块底面保留至少 3 mm 估算间隙。
    bottom = float(np.min(tips[..., 2]) - PICK_Z)
    if bottom < ceiling + 3:
        raise ValueError(f"验证下降净空不足，估算方块底面距桌 {bottom:.1f} mm，至少需要 {ceiling + 3:g} mm")


@dataclass(frozen=True)
class Path:
    """每行是一条 30 Hz 绝对请求。held 时末列表示夹住后的物理开度，只供几何计算。"""

    phase: str
    q: np.ndarray
    held: bool = False

    @property
    def end(self) -> np.ndarray:
        return self.q[-1]


@dataclass(frozen=True)
class Route:
    """审阅和预检完整路线。H 后用实际夹持开度及最后指令重算后半程。"""

    target: Cube
    score: float
    approach: list[Path]
    pick: list[Path]
    place: list[Path]
    slot: np.ndarray | None
    j3_offset_deg: float
    turn_frames: int = 0

    @property
    def paths(self) -> list[Path]:
        return self.approach + self.pick + self.place


@dataclass(frozen=True)
class Transfer:
    """H 处复核的投放点。保留几何目标供 B 对中，实际下发的路径另含关节补偿。"""

    slot: np.ndarray
    reference: list[Path]
    commands: list[Path]


def _gap(scene: Scene, target: Cube, xy: np.ndarray) -> float:
    """在指定观测中排除同一目标，检查预定中心或复拍中心的张爪空间。"""
    nearest = min(
        (np.linalg.norm(xy - c.top_mm[:2]) for c in scene.outside if c is not target), default=math.inf
    )
    return float(min(nearest, -scene.rim_clearance(xy), scene.obstacle_gap(xy)))


def _check_slot(scene: Scene, slot: np.ndarray) -> None:
    if not scene.rim or any(r.clearance(slot) < 20 for r in scene.rims):
        raise ValueError("框口内无有效释放点")
    if isinstance(scene, SlotScene):
        if not scene.safe_slot(slot):
            raise ValueError("预定落点净空不足，缺少可信空位或距框边过近")
    elif any(np.linalg.norm(c.top_mm[:2] - slot) < 31 for c in scene.inside):
        raise ValueError("投放点已被占用")


def rank(scene: Scene, start_xy: np.ndarray) -> list[tuple[Cube, float, float]]:
    """隔离度、拟合误差、离底座转轴的距离和搬运距离。最后还须通过全路径 IK。"""
    order = []
    for c in scene.outside:
        xy = c.top_mm[:2]
        space = _gap(scene, c, xy)
        radial = np.linalg.norm(xy - [38.8353, 0])
        cost = np.linalg.norm(xy - start_xy)
        if scene.rim is not None:
            cost += np.linalg.norm(xy - scene.rim.xy.mean(axis=0))
        score = (
            0.4 * min(space / 100, 1)
            + 0.25 * max(0, 1 - c.fit_px / 1.25)
            + 0.2 * max(0, 1 - abs(radial - 215) / 160)
            + 0.15 * max(0, 1 - cost / 650)
        )
        order.append((c, float(score), float(space)))
    return sorted(order, key=lambda item: (-item[1], *item[0].pixel))


def _jaw(q: np.ndarray, opening: float) -> np.ndarray:
    n = max(2, math.ceil(abs(q[5] - opening) * FPS / 16))
    rows = np.tile(q, (n + 1, 1))
    rows[:, 5] = np.linspace(q[5], opening, n + 1)
    return rows


class Planner:
    """复用悬停的六轴几何、转腕路径、速度和同机舵机范围。"""

    def __init__(self, arm: Arm, ready: np.ndarray, opening: float = OPEN) -> None:
        if not 16 <= opening <= 26:
            raise ValueError("本抓取工位预张开度需在 16 至 26%")
        self.arm = arm
        self.ready = ready.copy()
        self.opening = opening

    def _line(self, q: np.ndarray, end: np.ndarray, pitches: tuple[float, ...]) -> np.ndarray:
        for pitch in pitches:
            try:
                return self.arm.segment(q, end, pitch - self.arm.offset)
            except ValueError as exc:
                reason = str(exc)
        raise ValueError(f"逆解失败，终点 {end.round(1)} mm。{reason}")

    def check(self, route: list[Path], scene: Scene, target: Cube) -> None:
        """逐帧检查指尖、桌面、白框及其它方块，不以端点可达代替整段可达。"""
        previous = None
        for path in route:
            if previous is not None and not np.allclose(path.q[0], previous, atol=1e-5):
                raise ValueError(f"{path.phase} 路线衔接不连续")
            previous = path.end
            entering = path.phase in ("ready", "open", "S", "home")
            tips = np.stack(
                [
                    self.arm.forward(
                        q, require_down=not entering, entry_cube=target.top_mm if entering else None
                    )
                    for q in path.q
                ]
            )
            if len(path.q) > 1:
                self.arm.check_speed(path.q, tips.mean(axis=1))
            low = tips[:, :, 2].min(axis=1) - TABLE_Z
            if isinstance(scene, SlotScene) and path.phase == "lower":
                check_drop_height(tips, scene)
            xy = tips[:, :, :2]
            if path.phase != "ready" and low.min() < 5:
                raise ValueError(f"{path.phase} 指尖过低")
            if path.phase in ("B", "H") and low.min() < 75:
                raise ValueError("持物横移净空不足")
            for other in scene.outside:
                if other is target and not entering:
                    continue
                near = np.linalg.norm(xy - other.top_mm[:2], axis=2).min(axis=1) < 29
                if np.any(low[near] < SIDE_MM + 10):
                    raise ValueError(f"{path.phase} 可能碰到其它方块")
            if scene.exclusions and any(
                scene.obstacle_gap(p) < 29 for pair in xy[low < SIDE_MM + 10] for p in pair
            ):
                raise ValueError(f"{path.phase} 指尖接近未确认的框外障碍物")
            for rim in scene.rims:
                near = np.flatnonzero(low < rim.height_mm + 9)
                if any(rim.clearance(p) > -16 for pair in tips[near] for p in pair):
                    raise ValueError(f"{path.phase} 指尖与框沿净空不足")

    def approach(self, state: np.ndarray, target: Cube, contact_z: float | None) -> list[Path]:
        start = self.ready.copy()
        start[5] = state[5]
        entry = self.arm.to_start(state, start, target.top_mm, contact_z_mm=contact_z, reorient=True)
        opening = _jaw(start, self.opening)
        # 远处目标在 64° 不可达时逐度尝试，给悬停对中尽量多留俯仰余量。
        for pitch in (78, 74, 70, 67, 64, 63, 62, 61):
            try:
                plan = self.arm.plan(
                    opening[-1], target.top_mm, pitch_deg=pitch, gap_mm=TRIAL_GAP_MM, allow_high_start=True
                )
                plan.check_cube(target.top_mm)
                if np.max(abs(plan.outbound[:, 3])) > 90 or plan.outbound[:, 2].min() < -36:
                    raise ValueError("接近段 J3 或 J4 超出原试停范围")
                return [Path("ready", entry.outbound), Path("open", opening), Path("S", plan.outbound)]
            except ValueError as exc:
                reason = str(exc)
        raise ValueError(f"无法到达 S。{reason}")

    def recheck(self, scene: Scene, fresh: Scene, route: Route, until: Until) -> Scene:
        """复拍只能核准或否决原路线。两次定位各自允许的误差不能叠加侵占张爪空间。"""
        if type(scene) is not type(fresh):
            raise ValueError("复拍模式与预检模式不一致")
        if until != "place":
            scene, fresh = scene.share_obstacle(fresh)
            combined = scene
            aligned = scene.check(fresh, until=until)
        elif isinstance(scene, SlotScene) and isinstance(fresh, SlotScene):
            combined = scene.recheck(fresh, route)
            aligned = match(scene.outside, fresh.outside)
        else:
            aligned = scene.check(fresh)
            combined = replace(fresh, outside=scene.outside, extra_rims=fresh.extra_rims + scene.rims)
        if until == "place":
            combined = replace(combined, self_occlusions=scene.self_occlusions + fresh.self_occlusions)
        if not any(c is route.target for c in scene.outside):
            raise ValueError("复拍发现目标在框内或距框边过近，张爪空间不足")
        target = aligned[scene.number(route.target) - 1]
        if type(scene) is SlotScene:
            check_yaws(route.target.yaw_deg, target.yaw_deg)
        for view, locked in ((scene, route.target), (fresh, target)):
            for centre in (route.target, target):
                gap = _gap(view, locked, centre.top_mm[:2])
                if gap < MIN_GAP:
                    raise ValueError(f"复拍张爪空间不足，最小间距 {gap:.1f} mm，需要 {MIN_GAP:g} mm")
        if until == "place":
            if route.slot is None:
                raise ValueError("复拍缺少预定的投放点")
            _check_slot(combined, route.slot)
        # 路线仍锁定原目标对象，邻块按复拍位置更新。原图和复拍的框沿、遮挡一并保留。
        combined = replace(combined, outside=tuple(route.target if c is target else c for c in aligned))
        self.check(route.paths, combined, route.target)
        return combined

    def pick(self, start: np.ndarray, target: Cube) -> list[Path]:
        """几何替身。对准下降，补偿单侧活动指闭合时的中点位移，再直抬。"""
        centre = np.r_[target.top_mm[:2], PICK_Z]
        down = self._line(start, centre, (88, 85, 82, 78, 74, 70))
        close = _jaw(down[-1], GRIP)
        pitch = sum(down[-1, 1:4])
        for i in range(1, len(close)):
            q = close[i - 1].copy()
            q[5] = close[i, 5]
            close[i] = self.arm.solve(q, centre, pitch)
        return [Path("down", down), Path("G", close), self.lift(close[-1])]

    def lift(self, q: np.ndarray) -> Path:
        """保持实际开度和指尖中点 XY，避免带物横拖。"""
        end = self.arm.forward(q).mean(axis=0)
        end[2] = TRANSFER_Z
        return Path("L", self._line(q, end, (78, 74, 70, 66, 62, 82)), held=True)

    def home(self, start: np.ndarray, target: Cube) -> Path:
        """只从已抬起、已松开的空爪回到示教起点。"""
        end = self.ready.copy()
        end[5] = start[5]
        path = self.arm.to_start(start, end, target.top_mm, reorient=True)
        return Path("home", path.outbound)

    def place(self, start: np.ndarray, scene: Scene, target: Cube, slot: np.ndarray) -> list[Path]:
        """从 H 交接点出发。下降至框沿上方再张爪，避免未知框底高度的碰撞。"""
        scene.require_resolved()
        _check_slot(scene, slot)
        carry = self._line(start, np.r_[slot, TRANSFER_Z], (78, 74, 70, 66, 62))
        drop_z = TABLE_Z + scene.rim.height_mm + 18
        down = self._line(carry[-1], np.r_[slot, drop_z], (82, 78, 74, 70, 66, 62))
        release = _jaw(down[-1], self.opening)
        retreat = self.lift(release[-1])
        paths = [
            Path("B", carry, True),
            Path("lower", down, True),
            Path("R", release),
            Path("E", retreat.q),
            self.home(retreat.end, target),
        ]
        self.check(paths, scene, target)
        return paths

    def shifted(self, path: Path, offset: np.ndarray) -> Path:
        """在修正后的关节曲线上插入中点。保留所有原路径点，复核真实指尖速度。"""
        q = path.q + offset
        centres = np.stack([self.arm.forward(row).mean(axis=0) for row in q])
        if len(q) > 1:
            peak = np.linalg.norm(np.diff(centres, axis=0), axis=1).max() * FPS
            if peak > self.arm.speed_mm_s:
                slower = np.empty((2 * len(q) - 1, 6))
                slower[::2] = q
                slower[1::2] = (q[1:] + q[:-1]) / 2
                q = slower
        return Path(path.phase, q, path.held)

    def correct_drop(self, paths: list[Path], offset: np.ndarray, scene: Scene, target: Cube) -> list[Path]:
        """保持框上方对中时的关节补偿至撤离，再重新求回程。"""
        if [p.phase for p in paths] != ["lower", "R", "E", "home"] or offset[5] != 0:
            raise ValueError("放置路径或开度修正无效")
        corrected = [self.shifted(p, offset) for p in paths[:-1]]
        corrected.append(self.home(corrected[-1].end, target))
        self.check(corrected, scene, target)
        return corrected

    def transfer(self, pose: np.ndarray, offset: np.ndarray, scene: Scene, route: Route) -> Transfer:
        """从实测持物姿态重规划。先试预览位置，补偿后任一段不可用就换同框空位。"""
        if scene.rim is None or route.slot is None:
            raise ValueError("缺少已确认的白框或投放点")
        if isinstance(scene, SlotScene):
            slots = scene.slots(self.arm.forward(pose).mean(axis=0)[:2])
            if scene.safe_slot(route.slot):
                slots = [route.slot] + [p for p in slots if not np.allclose(p, route.slot)]
        else:
            slots = sorted(scene.slots(), key=lambda xy: np.linalg.norm(xy - route.slot))
        failures = []
        for slot in slots:
            try:
                reference = self.place(pose, scene, route.target, slot)
                if not np.any(offset):
                    return Transfer(slot, reference, reference)
                carry = self.shifted(reference[0], offset)
                self.check([carry], scene, route.target)
                rest = self.correct_drop(reference[1:], offset, scene, route.target)
                return Transfer(slot, reference, [carry, *rest])
            except ValueError as exc:
                failures.append(f"{slot.round(1)} mm {exc}")
        raise ValueError("实测 H 姿态下没有可行的框内投放路线。" + " / ".join(failures))

    def _route(
        self,
        state: np.ndarray,
        scene: Scene,
        target: Cube,
        score: float,
        until: Until,
        slots: list[np.ndarray],
        contact_z: float | None,
    ) -> Route:
        approach = self.approach(state, target, contact_z)
        turn_frames = 0
        if type(scene) is SlotScene:
            turn = turn_at_s(self.arm, approach[-1].end, target)
            turn_frames = len(turn) - 1
            approach[-1] = Path("S", np.vstack((approach[-1].q, turn[1:])))
        pick = [] if until == "hover" else self.pick(approach[-1].end, target)
        self.check(approach + pick, scene, target)
        if until != "place":
            return Route(target, score, approach, pick, [], None, self.arm.offset)
        if isinstance(scene, SlotScene):
            slots = scene.slots(target.top_mm[:2])
        elif len(scene.outside) > 1 or scene.inside:
            slots = sorted(slots, key=lambda p: np.linalg.norm(p - target.top_mm[:2]))
        reason = "没有可用投放位置"
        for slot in slots:
            try:
                place = self.place(pick[-1].end, scene, target, slot)
                return Route(target, score, approach, pick, place, slot, self.arm.offset, turn_frames)
            except ValueError as exc:
                reason = str(exc)
        raise ValueError(f"无法完成放置或撤离。{reason}")

    def choose(
        self,
        state: np.ndarray,
        scene: Scene,
        until: Until,
        *,
        contact_z: float | None = None,
        locked: Cube | None = None,
        rejected: dict[int, str] | None = None,
    ) -> Route:
        """预览时填充所有候选的拒绝原因。上力后重规划只求优先级最高的可行路线。"""
        if not scene.outside:
            raise ValueError("没有确认到框外方块，不能据此判定全部完成")
        slots = []
        if until == "place":
            scene.require_resolved()
            if scene.rim is None:
                raise ValueError("未定位到白框，请露出框口四边")
            slots = scene.slots()
            if not slots:
                raise ValueError("白框没有可用投放位置")
        reasons = []
        first = None
        xy = self.arm.forward(state, require_down=False).mean(axis=0)[:2]
        for target, score, gap in rank(scene, xy):
            if locked is not None and target is not locked:
                continue
            try:
                if gap < MIN_GAP:
                    raise ValueError(f"张爪空间不足，距邻块或框边 {gap:.1f} mm，需要 {MIN_GAP:g} mm")
                route = self._route(state, scene, target, score, until, slots, contact_z)
                if rejected is None:
                    return route
                if first is None:
                    first = route
            except ValueError as exc:
                number = scene.number(target)
                reasons.append(f"#{number} {target.pixel.round().astype(int).tolist()} {exc}")
                if rejected is not None:
                    rejected[number] = str(exc)
        if first is not None:
            return first
        raise ValueError("无可用路线。" + " / ".join(reasons))
