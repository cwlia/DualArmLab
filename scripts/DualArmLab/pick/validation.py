"""单独启用的标定验证。分开处理框外选块、框内占用和成功计数。"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..hover_vision import FRAMES, SIDE_MM
from . import free_area, interior
from .scene import MIN_GAP, Rim, Scene, _align, match, stable_cubes

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..hover_vision import Cube
    from .plan import Route

CORNER_MM = 7.0
ATTEMPTS = 3
SCAN_SECONDS = 3.0


class RecaptureError(ValueError):
    """一批静态图像不可靠。不能用于吞掉硬件、限位、规划或已确认的场景变化。"""


class RimNotReadyError(RecaptureError):
    """仅指本批缺失框沿或框口拟合不稳定，不能用于重试设备或规划错误。"""


class RepreviewError(ValueError):
    """确认后的场景变了。仅在写入之前作废本轮口令，重新预检。"""


class RimRepreviewError(RepreviewError):
    """仅限 PLACE 后、任何写入之前的复拍。不可从运动或持物阶段抛出。"""


def retry[T](
    operation: Callable[[], T],
    *,
    attempts: int = ATTEMPTS,
    wait_for_rim: bool = False,
    progress: Callable[[str], None] | None = None,
) -> T:
    n = 0
    batches = 0
    while n < attempts:
        batches += 1
        try:
            result = operation()
        except RecaptureError as exc:
            if progress:
                progress(f"第 {batches} 批 · {exc}")
            if wait_for_rim and isinstance(exc, RimNotReadyError):
                print(f"盒口第 {batches} 批。{exc}。继续采新帧，Ctrl+C 取消。", flush=True)
            else:
                n += 1
                if n == attempts:
                    raise
                print(f"验证识别 {n}/{attempts} 未通过，重新采集完整画面。{exc}", flush=True)
            time.sleep(0.25)
        else:
            if wait_for_rim:
                print(f"第 {batches} 批盒口 {FRAMES}/{FRAMES} 帧稳定，继续预检，未上力。", flush=True)
            return result
    raise ValueError("识别轮数无效")


def wait_park[T](read: Callable[[], T]) -> T:
    """只允许卸力时重做完整静止采样。其它异常直接交回原保护。"""
    deadline = time.monotonic() + 3
    while True:
        try:
            return read()
        except ValueError as exc:
            text = str(exc)
            transient = (
                text == "从臂未停稳，请检查支撑"
                or text.startswith("J6 开度变化超过 1 个百分点")
                or (text.startswith("J") and text.endswith("°，请保持静止"))
            )
            if not transient or time.monotonic() + 0.85 > deadline:
                raise
            print("从臂尚未停稳，未上力，重新采样。", flush=True)
            time.sleep(0.1)


def check_burst(rims: Sequence[Rim]) -> None:
    """只给单批内局部角点拟合留余量。整盒平移、跨批和持物后的复核仍限 5 mm。"""
    for rim in rims[1:]:
        rims[0].check(rim, tolerance=CORNER_MM)
        if np.linalg.norm(rims[0].xy.mean(axis=0) - rim.xy.mean(axis=0)) > 5:
            raise ValueError("同批框口中心变化超过 5 mm")


@dataclass(frozen=True)
class ValidationScene(Scene):
    areas: tuple[free_area.FreeArea, ...] = ()
    released: tuple[tuple[float, float], ...] = ()
    count_reliable: bool = True

    @property
    def inside_label(self) -> str:
        if not self.count_reliable:
            return "框内计数待核对"
        return super().inside_label

    def require_resolved(self) -> None:
        if self.obstacles:
            raise ValueError("框外有未确认的方块轮廓，暂停验证")

    def safe_slot(self, point: np.ndarray, *, release: bool = False) -> bool:
        edge = free_area.RIM_RELEASE_MM if release else free_area.RIM_PLAN_MM
        return (
            bool(self.rims and self.areas)
            and np.isfinite(point[:2]).all()
            and all(r.clearance(point) >= edge for r in self.rims)
            and all(a.clearance(point) >= free_area.CORE_MM for a in self.areas)
        )

    def ranked_slots(self, source: np.ndarray | None = None) -> list[tuple[np.ndarray, float]]:
        """保留不同位置的备选点，避免逆解失败时连续试同一小片区域。"""
        points, scores = free_area.rank_points(self.areas, self.rims, self.released, source)
        ranked = []
        for _ in range(12):
            if not len(points):
                break
            i = int(np.argmax(scores))
            if not np.isfinite(scores[i]):
                break
            point = points[i]
            if self.safe_slot(point):
                ranked.append((point, float(scores[i])))
            scores[np.linalg.norm(points - point, axis=1) < 8] = -np.inf
        return ranked

    def slots(self, source: np.ndarray | None = None) -> list[np.ndarray]:
        return [p for p, _ in self.ranked_slots(source)]

    def show_area(self, image: np.ndarray, camera) -> np.ndarray:
        from .rim_check import project

        view = image.copy()
        if self.rim is None or not self.areas:
            return view
        safe, _ = free_area.rank_points(self.areas, self.rims, self.released, None)
        if len(safe):
            uv = project(camera, safe, camera.table_d_m * 1000 + self.rim.height_mm)
            x, y = np.rint(uv).astype(int).T
            valid = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
            view[y[valid], x[valid]] = [120, 235, 90]
        return view

    def remember(self, old: ValidationScene, release: np.ndarray | None = None) -> ValidationScene:
        points = old.released
        if release is not None:
            points += (tuple(map(float, release[:2])),)
            # 松爪后场景已改变，新一轮采用新拍的占用图。上一轮的实测松爪点只参与分散评分。
            return replace(self, released=points)
        return replace(self, released=points, areas=self.areas + old.areas)

    def recheck(self, fresh: ValidationScene, route: Route) -> ValidationScene:
        self.require_resolved()
        fresh.require_resolved()
        self.check_rim(fresh)
        matched = match(self.outside, fresh.outside)
        target = matched[self.number(route.target) - 1]
        combined = fresh.remember(self)
        combined = replace(combined, outside=self.outside, extra_rims=fresh.extra_rims + self.rims)
        if (
            -combined.rim_clearance(target.top_mm) < MIN_GAP
            or -combined.rim_clearance(route.target.top_mm) < MIN_GAP
        ):
            raise ValueError("复拍目标距框沿过近")
        if any(
            np.linalg.norm(target.top_mm[:2] - c.top_mm[:2]) < MIN_GAP
            for c in fresh.outside
            if c is not target
        ):
            raise ValueError("复拍发现邻块过近")
        if route.slot is None or not combined.safe_slot(route.slot):
            raise ValueError("复拍发现预定落点净空不足")
        return combined

    def after_release(
        self, fresh: ValidationScene, target: Cube, release: np.ndarray
    ) -> tuple[ValidationScene, Cube | None]:
        """外部物体移动、落在桌上仍停止。只有框内计数缺证据时才允许继续。"""
        self.require_resolved()
        fresh.require_resolved()
        self.check_rim(fresh)
        match([c for c in self.outside if c is not target], fresh.outside, 4)
        following = fresh.remember(self, release)
        if not (self.count_reliable and fresh.count_reliable):
            return following, None
        added = [
            c
            for c in fresh.inside
            if all(np.linalg.norm(c.top_mm[:2] - old.top_mm[:2]) > 5 for old in self.inside)
        ]
        if len(added) != 1:
            return following, None
        try:
            match(self.inside, [c for c in fresh.inside if c is not added[0]], 5)
        except ValueError:
            return following, None
        return following, added[0]


def build_scene(camera, frames, groups, rims, obstacles) -> ValidationScene:
    """框外仍须全帧一一匹配。框内即使无法稳定计数，也保留每帧的占用证据。"""
    reference = rims[0].xy
    median = np.median([_align(r.xy, reference) for r in rims], axis=0)
    best = min(rims, key=lambda r: np.linalg.norm(_align(r.xy, reference) - median))
    outside, inside = [], []
    uncertain = False
    for group in groups:
        table, box = [], []
        for cube in group:
            margins = [r.clearance(cube.top_mm) for r in rims]
            if min(margins) >= SIDE_MM / 2:
                box.append(cube)
            elif min(margins) >= 0:
                # 在所有框口内但贴边的轮廓只影响计数，空位仍取自六张原图。
                uncertain = True
            elif max(margins) < -SIDE_MM:
                table.append(cube)
            else:
                raise ValueError("方块与框边过近，无法确认在框内还是框外")
        outside.append(table)
        inside.append(box)

    confirmed = stable_cubes(outside)
    # 空位取自原图。补检只用于统计，无法分割的区域可以否决落点，不能赋予运动许可。
    regions = {}
    for frame, rim, row in zip(frames, rims, inside, strict=True):
        try:
            if rim.blue:
                from .validation_rim import blue_mask

                # 只在计数副本里剔除有色盒壁，保留非蓝色暗块的原始轮廓与疑似占用。
                # 空位一律由下方 measure 在未经改写的原图上求交。
                frame = frame.copy()
                frame[blue_mask(frame)] = 180
            extra, unknown = interior.inspect(camera, frame, rim, row)
        except ValueError:
            uncertain = True
            continue
        row.extend(extra)
        regions.update((item.box_px, item) for item in unknown)
    area = free_area.measure(camera, frames, rims, excluded=tuple(regions))
    reliable = not regions and not uncertain
    try:
        counted = stable_cubes(inside)
    except ValueError:
        counted, reliable = (), False
    return ValidationScene(
        outside=confirmed,
        inside=counted,
        rim=best,
        extra_rims=tuple(r for r in rims if r is not best),
        unresolved=tuple(regions.values()),
        obstacles=obstacles,
        areas=(area,),
        count_reliable=reliable,
    )


def capture(
    read: Callable[[], list[np.ndarray]],
    camera,
    height: float,
    *,
    minimum: int = 0,
    snapshot: bool = False,
    wait_for_rim: bool = False,
    progress: Callable[[str], None] | None = None,
    samples: list | None = None,
    diagnostic: Callable | None = None,
    guide: Rim | None = None,
) -> tuple[ValidationScene, list[np.ndarray]]:
    """仅口令前可持续等盒口。离线单图、确认后复拍、持物扫描均不能无限等。"""
    from .scene import observe

    if wait_for_rim and (snapshot or guide is not None):
        raise ValueError("持续等待仅用于口令前的实时初检")
    frames = []

    def once():
        nonlocal frames
        if samples is not None:
            samples.clear()
        frames = read()
        try:
            scene = observe(
                camera,
                frames,
                height,
                validation=True,
                snapshot=snapshot,
                rim_samples=samples,
                validation_guide=guide,
            )
            if not isinstance(scene, ValidationScene):
                raise RuntimeError("验证入口缺少占用检查")
            scene.require_resolved()
            if len(scene.outside) < minimum:
                raise ValueError("画面中可确认的框外方块少于请求数量")
            if minimum and not scene.slots():
                raise ValueError("多帧交集内没有同时满足框沿余量与中心空位的投放点")
            return scene, frames
        except RimNotReadyError:
            raise
        except ValueError as exc:
            raise RecaptureError(str(exc)) from exc

    try:
        return retry(once, attempts=1 if snapshot else ATTEMPTS, wait_for_rim=wait_for_rim, progress=progress)
    except RecaptureError as exc:
        if diagnostic is not None and frames:
            diagnostic(frames, exc)
        raise
