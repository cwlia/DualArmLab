"""白色或深蓝色浅框、20 mm 黑块工位的空白区域。输入仅为原始画面和框沿，不依赖单块拟合。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..hover_vision import SIDE_MM
from .rim_check import project

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..vision_calibration import TopCalibration
    from .scene import Rim


@dataclass(frozen=True)
class FreeArea:
    """基座 XY 平面 1 mm 网格。数值是到最近非空白区的保守距离，单位 mm。"""

    origin: np.ndarray
    distance: np.ndarray
    centre_distance: np.ndarray

    def clearance(self, xy: np.ndarray, *, centres: bool = False) -> float:
        if not np.isfinite(xy[:2]).all():
            return 0
        x, y = np.rint(xy[:2] - self.origin).astype(int)
        if not (0 <= y < self.distance.shape[0] and 0 <= x < self.distance.shape[1]):
            return 0
        return float((self.centre_distance if centres else self.distance)[y, x])

    def candidates(self) -> np.ndarray:
        return np.argwhere(self.distance >= CORE_MM)[:, ::-1] + self.origin

    def sample(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """多次观测的框口可能有像素抖动，按基座坐标取值，超出网格视为不可见。"""
        x, y = (xy - self.origin).T
        valid = (x >= 0) & (x < self.distance.shape[1]) & (y >= 0) & (y < self.distance.shape[0])
        result = np.zeros((2, len(xy)))
        result[0, valid] = self.distance[y[valid], x[valid]]
        result[1, valid] = self.centre_distance[y[valid], x[valid]]
        return result[0], result[1]


# 只要求中心附近有可信空位，边角可以与已有物块的投影重叠。31 mm 只作分散评分尺度。
CORE_MM = SIDE_MM / 4
SPREAD_MM = 31.0
RIM_PLAN_MM = 20.0
RIM_RELEASE_MM = 19.0


def _edge_distance(rim: Rim, points: np.ndarray) -> np.ndarray:
    """凸框内点到最近边的有符号距离。兼容顺、逆时针角点，外侧一律排除。"""
    edge = np.roll(rim.xy, -1, axis=0) - rim.xy
    length = np.linalg.norm(edge, axis=1)
    if not np.isfinite(length).all() or (length < 1).any() or not cv2.isContourConvex(np.float32(rim.xy)):
        raise ValueError("框沿不构成有效凸四边形")
    normal = np.column_stack((-edge[:, 1], edge[:, 0])) / length[:, None]
    normal *= np.sign(((rim.xy.mean(axis=0) - rim.xy) * normal).sum(axis=1))[:, None]
    return (points @ normal.T - (rim.xy * normal).sum(axis=1)).min(axis=1)


def rank_points(
    areas: Sequence[FreeArea],
    rims: Sequence[Rim],
    released: Sequence[tuple[float, float]],
    source: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """仅标定验证。先求所有观测共同认可的落点中心，再对可用点排序。"""
    if not areas or not rims:
        return np.empty((0, 2)), np.empty(0)
    points = areas[0].candidates()
    edge = np.minimum.reduce([_edge_distance(r, points) for r in rims])
    radius, gap = np.minimum.reduce([a.sample(points) for a in areas])
    ok = (edge >= RIM_PLAN_MM) & (radius >= CORE_MM)
    points = points[ok].astype(float)
    if not len(points):
        return points, np.empty(0)
    # 空位优先看最大连续半径，兼顾远离疑似占用中心。没有历史或起点时该项对所有点相同。
    white = 0.75 * np.minimum(radius[ok] / SIDE_MM, 1) + 0.25 * np.minimum(gap[ok] / SPREAD_MM, 1)
    # 同等空位下优先留出几毫米复拍余量，超过 4 mm 后增益变缓，不新增硬门槛。
    extra = edge[ok] - RIM_PLAN_MM
    border = 0.5 * np.minimum(extra / 4, 1) + 0.5 * np.minimum(extra / SIDE_MM, 1)
    history = np.ones(len(points))
    for past in released:
        history = np.minimum(history, np.linalg.norm(points - past, axis=1) / SPREAD_MM)
    travel = np.ones(len(points))
    if source is not None:
        distance = np.linalg.norm(points - source[:2], axis=1)
        travel = 1 - np.minimum((distance - distance.min()) / 120, 1)
    score = 0.5 * white + 0.3 * border + 0.1 * history + 0.1 * travel
    return points, score


def _distance(mask: np.ndarray, border: int = 0) -> np.ndarray:
    return cv2.distanceTransform(np.pad(mask, 1, constant_values=border), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]


def _blank(frame: np.ndarray, rim: Rim) -> np.ndarray:
    """按盒口颜色取局部平滑的盒底。遮挡、反光、明显阴影和强边缘均不作空白。"""
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(rim.pixels).astype(np.int32), 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sample = gray[mask != 0]
    if sample.size < 400:
        raise ValueError("可见框口过小，无法确认空白区")
    if rim.blue:
        from .validation_rim import blue_mask

        # 蓝盒按蓝通道对比度而非灰度估计明暗。黑块、孔洞和强反光不参与估计。
        pigment = (mask != 0) & blue_mask(frame)
        b = frame[..., 0]
        if pigment.sum() < 400:
            return np.zeros_like(mask)
        level = np.percentile(b[pigment], 75)
        smooth = (cv2.dilate(b, None) - cv2.erode(b, None)) <= 22
        visible = pigment & smooth & (b >= max(48, level * 0.76)) & (b <= level * 1.35)
        return cv2.erode(visible.astype(np.uint8), None)
    floor = float(np.percentile(sample, 75))
    # 不能用一片均匀暗区给自己定白点。只允许本工位的浅色盒底。
    spread = cv2.dilate(gray, None) - cv2.erode(gray, None)
    return (
        (mask != 0)
        & (gray >= max(115, floor * 0.78))
        & (gray < 245)
        & (np.ptp(frame, axis=2) <= 35)
        & (spread <= 30)
    ).astype(np.uint8)


def measure(
    camera: TopCalibration,
    frames: Sequence[np.ndarray],
    rims: Sequence[Rim],
    *,
    excluded: Sequence[tuple[int, int, int, int]] = (),
) -> FreeArea:
    """取整批可信像素交集，再沿方块高度扫描射线，避免把偏视造成的遮挡误当空位。"""
    if not frames or len(frames) != len(rims):
        raise ValueError("空白区域缺少逐帧框沿")
    reference = rims[0].xy
    if not np.isfinite(reference).all() or np.ptp(reference, axis=0).max() > 180:
        raise ValueError("框口范围异常")
    origin = np.floor(reference.min(axis=0)).astype(int) - 2
    w, h = np.ceil(reference.max(axis=0) - origin).astype(int) + 3
    grid = np.indices((h, w)).transpose(1, 2, 0)[:, :, ::-1] + origin
    roi = np.ones(frames[0].shape[:2], dtype=np.uint8)
    for frame, rim in zip(frames, rims, strict=True):
        roi &= _blank(frame, rim)
    for x, y, width, height in excluded:
        roi[y : y + height, x : x + width] = 0
    free = np.ones((h, w), dtype=np.uint8)
    shadow = np.ones_like(free)
    # 空位按两层方块的高度范围投影求交，减少斜视时把上层遮挡当成空白的情况。
    # 这只检验视线，不测量堆高。疑似底层方块中心仍按第一层的阴影估算。
    for z in np.linspace(0, 2 * SIDE_MM, 11):
        uv = project(camera, grid, camera.table_d_m * 1000 + z)
        visible = cv2.remap(
            roi, uv.astype(np.float32), None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
        )
        free &= visible
        if z <= SIDE_MM:
            shadow &= 1 - visible
    # 20 mm 黑块贯穿整个高度。求能容纳内切圆的所有可能中心，不切分、不计数。
    # 轮廓含 1 mm 采样余量，中心掩码再向外保留 1 mm。中心间距只影响评分。
    possible = _distance(shadow, border=1) >= SIDE_MM / 2 - 1
    centre_distance = _distance((~possible).astype(np.uint8), border=1)
    return FreeArea(origin, np.maximum(0, _distance(free) - 1.5), np.maximum(0, centre_distance - 1))
