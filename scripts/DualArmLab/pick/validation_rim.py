"""仅用于标定验证的同尺寸白盒和深蓝盒。用当帧边缘拟合位姿，输出上口内沿。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from . import box_review as review, rim_check as rc
from .scene import Rim, detect_rim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..vision_calibration import TopCalibration

# base_link 平面内局部坐标依次为长、短轴，单位均为 mm。
INNER = (103.0, 82.0)
OUTER = (105.0, 84.0)
FLOOR = (99.0, 76.0)
HEIGHT = 42.0
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


def dimensions(xy: np.ndarray) -> np.ndarray:
    edges = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    return np.sort((edges[:2] + edges[2:]) / 2)[::-1]


def plausible(xy: np.ndarray) -> bool:
    """初值也要核对尺寸。不能将错误的大框缩小后直接当作开口。"""
    if xy.shape != (4, 2) or not np.isfinite(xy).all() or not cv2.isContourConvex(np.float32(xy)):
        return False
    # 旋转后 77 mm 可能表示成 76.99999999999999，舍掉浮点尾差再比较。
    size = dimensions(xy).round(6)
    # 只在外沿之外再留 3 mm 初定位误差。明显靠近盒底尺寸的四边形不作上口初值。
    if np.all(abs(size - FLOOR) <= 1):
        return False
    return bool(np.all((np.array(INNER) - 5 <= size) & (size <= np.array(OUTER) + 3)))


def _board_pattern(gray: np.ndarray, px: np.ndarray) -> bool:
    """拒绝腕摄板上的大块深色基板和密集亮焊点，独立于盒内方块计数。"""
    x, y, w, h = cv2.boundingRect(np.float32(px))
    patch = gray[y : y + h, x : x + w]
    mask = cv2.fillConvexPoly(np.zeros_like(patch), np.int32(px - [x, y]), 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(((patch < 75) & (mask != 0)).astype(np.uint8))
    if n < 2:
        return False
    i = int(stats[1:, 4].argmax()) + 1
    if stats[i, 4] < mask.sum() * 0.12:
        return False
    hull = cv2.convexHull(cv2.findNonZero((labels == i).astype(np.uint8)))
    zone = cv2.fillConvexPoly(np.zeros_like(patch), hull, 1)
    spots = cv2.connectedComponentsWithStats(((patch > 115) & (zone != 0)).astype(np.uint8))[2][1:, 4]
    return bool(np.count_nonzero((spots >= 2) & (spots <= 60)) >= 12)


def _model(camera: TopCalibration, centre: np.ndarray, u: np.ndarray, v: np.ndarray) -> Rim | None:
    xy = centre + (CORNERS * (np.array(INNER) / 2)) @ np.stack((u, v))
    px = rc.project(camera, xy, camera.table_d_m * 1000 + HEIGHT)
    if not np.isfinite(px).all() or (px < 2).any() or (px >= [638, 478]).any():
        return None
    return Rim(px, xy, HEIGHT)


def _axis_scores(camera, image, centre, normal, tangent, axis):
    """在上沿平面扫描两条相对的边，共享同一中心偏移，不允许独立拉伸长宽。"""
    offset = np.arange(-8, 8.1, 0.5)
    # 顶部边唇每侧仅 1 mm，按其中心寻找亮度跃变，输出时再取内沿。
    radius = (INNER[axis] + OUTER[axis]) / 4
    along = np.linspace(-0.34, 0.34, 36) * INNER[1 - axis]
    # (角度, 对边, 平移, 内外采样, 沿边采样, XY)
    cross = offset[None, :, None] + np.array([-1, 1])[:, None, None] * (radius + np.array([-2, 2]))
    xy = (
        centre
        + normal[:, None, None, None, None, :] * cross[..., None, None]
        + tangent[:, None, None, None, None, :] * along[:, None]
    )
    uv = rc.project(camera, xy, camera.table_d_m * 1000 + HEIGHT)
    sample = cv2.remap(image, uv.reshape(-1, len(along), 2).astype(np.float32), None, cv2.INTER_LINEAR)
    sample = sample.reshape(*xy.shape[:-1], 3).astype(np.float32)
    gray = sample.mean(-1)
    tint = sample[..., 0] - sample[..., 2]
    # 不让黑块、空洞和画面外区域贡献边缘分。沿边要求成片同向跃变。
    valid = np.min(gray, axis=-2) > 75
    delta = (gray[..., 1, :] - gray[..., 0, :]) * valid
    colour = (tint[..., 1, :] - tint[..., 0, :]) * valid
    strength = abs(np.clip(delta, -24, 24).mean(-1)) + 0.85 * abs(np.clip(colour, -18, 18).mean(-1))
    coverage = np.maximum((delta >= 4).mean(-1), (delta <= -4).mean(-1))
    strength[(coverage < 0.34) | (strength < 2)] = -np.inf
    scores = strength.sum(axis=1)
    best = scores.argmax(axis=1)
    return scores.max(axis=1), offset[best]


def _matches_opening(camera, frame, rim):
    """独立测量每条边附近的亮度跃变，不能拿拟合输出的固定尺寸当观测证据。"""
    edges = np.roll(rim.xy, -1, axis=0) - rim.xy
    mid = rim.xy + edges / 2
    axes = mid - rim.xy.mean(axis=0)
    radius = np.linalg.norm(axes, axis=1)
    normal = axes / radius[:, None]
    offset = np.arange(-6, 6.1, 0.5)
    line = (
        mid[:, None, None, :]
        + edges[:, None, None, :] * np.linspace(-0.32, 0.32, 40)[:, None]
        + normal[:, None, None, :] * offset[:, None, None]
    )
    px = rc.project(camera, line, camera.table_d_m * 1000 + HEIGHT)
    sample = cv2.remap(frame, px.reshape(-1, 40, 2).astype(np.float32), None, cv2.INTER_LINEAR)
    gray = sample.reshape(4, len(offset), 40, 3).mean(-1)
    before, after = gray[:, :-4], gray[:, 4:]
    step = np.clip(after - before, -24, 24) * (np.minimum(before, after) > 75)
    score = abs(step.mean(-1))
    shift = offset[2:-2]
    best = shift[(score - 0.5 * abs(shift)).argmax(axis=1)]
    distance = radius + best
    size = np.sort(distance[:2] + distance[2:])[::-1].round(6)
    # 同时贴近底部与上沿、或偏离实测范围时一律拒绝。
    return (
        score.max(axis=1).min() >= 2
        and np.all(size >= np.array(INNER) - 4)
        and np.all(size <= np.array(OUTER) + 3)
        and np.linalg.norm(size - INNER) + 0.1 < np.linalg.norm(size - FLOOR)
    )


def _bright_rim(gray: np.ndarray, pixels: np.ndarray) -> bool:
    """无侧壁色差信息时，四边都必须有连续的亮窄带，单条明暗分界不算。"""
    for a, b in zip(pixels, np.roll(pixels, 1, axis=0), strict=True):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        xy = a + np.linspace(0.18, 0.82, 30)[:, None, None] * edge + np.arange(-7, 8)[:, None] * normal
        strip = cv2.remap(
            gray, xy.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        median = np.median(strip, axis=0)
        if median[3:-3].max() < max(median[0], median[-1]) + 20:
            return False
    return True


def _monochrome(frame: np.ndarray) -> bool:
    return np.array_equal(frame[:, :, 0], frame[:, :, 1]) and np.array_equal(frame[:, :, 1], frame[:, :, 2])


def _fit(camera: TopCalibration, frame: np.ndarray, seed: Rim) -> Rim | None:
    if not plausible(seed.xy):
        return None
    centre = seed.xy.mean(axis=0)
    edges = np.roll(seed.xy, -1, axis=0) - seed.xy
    axes = edges[:2] - edges[2:]
    u = axes[np.argmax(np.linalg.norm(axes, axis=1))]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if _monochrome(frame):
        # 无色差时只接受仿真工位的高亮白线，按实测内口重新投影后也必须四边可见。
        u = u / np.linalg.norm(u)
        rim = _model(camera, centre, u, np.array([-u[1], u[0]]))
        if (
            rim is None
            or not _bright_rim(gray, rim.pixels)
            or not review._support(gray, rim.pixels)
            or _board_pattern(gray, rim.pixels)
        ):
            return None
        return rim
    theta = np.arctan2(u[1], u[0]) + np.deg2rad(np.arange(-5, 5.1, 0.5))
    along = np.column_stack([np.cos(theta), np.sin(theta)])
    across = np.column_stack([-np.sin(theta), np.cos(theta)])
    a, x = _axis_scores(camera, frame, centre, along, across, 0)
    b, y = _axis_scores(camera, frame, centre, across, along, 1)
    best, quality = None, -np.inf
    for i in np.argsort(-(a + b)):
        score = a[i] + b[i]
        if score < 40:
            break
        origin = centre + x[i] * along[i] + y[i] * across[i]
        rim = _model(camera, origin, along[i], across[i])
        if rim is None:
            continue
        wall = review._wall_score(camera, frame, rim)
        if wall < 8 or not review._support(gray, rim.pixels) or review._gripper_plate(gray, rim.pixels):
            continue
        merit = score + 1.25 * wall
        if merit > quality and not _board_pattern(gray, rim.pixels) and _matches_opening(camera, frame, rim):
            best, quality = rim, merit
    return best


def blue_mask(frame: np.ndarray) -> np.ndarray:
    """BGR 原帧中可信的蓝色材料。要求绝对蓝色分量差，避免黑块噪声的高饱和色相。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (105, 100, 32), (132, 255, 210))
    contrast = cv2.subtract(frame[..., 0], np.maximum(frame[..., 1], frame[..., 2]))
    return (blue != 0) & (contrast >= 18)


def _blue_edges(frame: np.ndarray, mask: np.ndarray, rim: Rim) -> bool:
    """四边均需看到蓝色内壁和浅色桌面。避开圆角，在两侧提手孔附近采多条线。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 留出边界栅格化的像素，避免把斜边上的白桌锯齿当成板上焊点。
    centre = rim.pixels.mean(axis=0)
    if _board_pattern(gray, centre + 0.92 * (rim.pixels - centre)):
        return False
    edges = np.roll(rim.pixels, -1, axis=0) - rim.pixels
    mid = rim.pixels + edges / 2
    normal = centre - mid
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    line = mid[:, None, :] + np.linspace(-0.33, 0.33, 40)[:, None] * edges[:, None, :]
    pos = line[:, None] + normal[:, None, None, :] * np.array([-6, -4, 2, 3, 4, 5, 7, 9, 11])[:, None, None]
    x, y = np.rint(pos).astype(int).transpose(3, 0, 1, 2)
    if x.min() < 0 or y.min() < 0 or x.max() >= gray.shape[1] or y.max() >= gray.shape[0]:
        return False
    colour = mask[y, x]
    level = gray[y, x]
    table = ((level[:, :2] > 85) & ~colour[:, :2]).all(axis=1)
    # 短边有提手孔，孔前窄唇可独立提供蓝色依据，不能要求孔内也为蓝色。
    lip = colour[:, 2:6]
    wall = (lip.sum(axis=1) >= 2) | (lip.any(axis=1) & colour[:, -2:].all(axis=1))
    if ((table & wall).mean(axis=1) < 0.75).any():
        return False
    # 实物的侧壁比可见盒底暗。只看到一片纯蓝色平面时不推断其为容器。
    surface = cv2.fillConvexPoly(np.zeros_like(gray), np.int32(rim.pixels), 1)
    interior = (cv2.erode(surface, np.ones((23, 23), np.uint8)) != 0) & mask
    if interior.sum() < 200:
        return False
    wall_blue = np.median(frame[y[:, 2:], x[:, 2:], 0], axis=(1, 2))
    floor_blue = np.percentile(frame[..., 0][interior], 75)
    return bool(np.count_nonzero(floor_blue - wall_blue >= 10) >= 2)


def _blue_rim(camera: TopCalibration, frame: np.ndarray) -> tuple[bool, Rim | None]:
    """有大面积蓝色候选时拒绝借用白盒拟合。逐帧在盒沿高度实测长宽。"""
    mask = blue_mask(frame)
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    large = [c for c in contours if cv2.contourArea(c) >= 3500]
    if len(large) != 1:
        return bool(large), None
    contour = large[0]
    hull = cv2.convexHull(contour)
    if cv2.contourArea(contour) < 0.92 * cv2.contourArea(hull):
        return True, None
    try:
        xy = np.float32(rc.plane(camera, hull[:, 0], HEIGHT))
    except ValueError:
        return True, None
    if not np.isfinite(xy).all():
        return True, None
    rect = cv2.minAreaRect(xy)
    corners = cv2.boxPoints(rect).astype(float)
    size = dimensions(corners)
    if not plausible(corners) or np.linalg.norm(size - INNER) >= np.linalg.norm(size - FLOOR):
        return True, None
    if cv2.contourArea(xy) < 0.90 * np.prod(size):
        return True, None
    edges = np.diff(corners, axis=0)
    u = edges[np.argmax(np.linalg.norm(edges, axis=1))] / size[0]
    rim = _model(camera, np.array(rect[0]), u, np.array([-u[1], u[0]]))
    if rim is None or not _blue_edges(frame, mask, rim):
        return True, None
    return True, Rim(rim.pixels, rim.xy, HEIGHT, blue=True)


def detect(camera: TopCalibration, frame: np.ndarray, height: float, guide: Rim | None = None) -> Rim | None:
    """上一帧只提供搜索初值。局部失败时重新找四边，不采用未核对的直线框。"""
    if not np.isclose(height, HEIGHT, atol=1e-6, rtol=0):
        raise ValueError("标定验证要求实测盒口离桌 42 mm，请核对盒子和标定配置")
    if not _monochrome(frame):
        blue, rim = _blue_rim(camera, frame)
        if blue:
            return rim if guide is None or guide.blue else None
    if guide is not None and guide.blue:
        return None
    if _monochrome(frame):
        # 无色差的仿真白框使用四条高对比直边。不能用它为真实彩色画面兜底。
        raw = detect_rim(camera, frame, height)
        return _fit(camera, frame, raw) if raw is not None else None
    if guide is not None:
        found = _fit(camera, frame, guide)
        if found is not None:
            return found
    proposal = review.refine(camera, frame, height, strict=True)
    return _fit(camera, frame, proposal[0]) if proposal is not None else None


def series(
    camera: TopCalibration, frames: Sequence[np.ndarray], height: float, guide: Rim | None = None
) -> list[Rim | None]:
    """逐帧独立核对，首帧为同批共同初值，杜绝逐帧累积漂移。"""
    results = []
    for frame in frames:
        found = detect(camera, frame, height, guide)
        if found is not None and (not results or guide is None):
            guide = found
        results.append(found)
    # 首帧全图搜索失败时可借用同批定位作为搜索中心，但必须重验该帧自身四边。
    if guide is not None and not guide.blue:
        for i, found in enumerate(results):
            if found is None and not _monochrome(frames[i]):
                if not _blue_rim(camera, frames[i])[0]:
                    results[i] = _fit(camera, frames[i], guide)
    return results
