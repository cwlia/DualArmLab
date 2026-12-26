"""框内二次分割。粘连估计只供显示，不能当成已验证的方块、空位或投放成功。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..hover_vision import SIDE_MM, _fit, fit_contour

if TYPE_CHECKING:
    from ..hover_vision import Cube
    from ..vision_calibration import TopCalibration
    from .scene import Rim


@dataclass(frozen=True)
class Unresolved:
    box_px: tuple[int, int, int, int]
    pair_px: tuple[tuple[int, int], ...] = ()


def _pair(camera: TopCalibration, rim: Rim, contour: np.ndarray) -> tuple[tuple[int, int], ...]:
    """只有相对两侧均有凹口、两半各像一块且间距合理时，才显示疑似双块。"""
    centre, size, angle = cv2.minAreaRect(contour)
    short, long = sorted(size)
    if not (12 <= short <= 48 and 1.45 * short <= long <= 2.65 * short and long <= 96):
        return ()
    hull = cv2.convexHull(contour, returnPoints=False)
    if len(hull) < 4:
        return ()
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:  # 单像素相连会形成自交轮廓
        return ()
    if defects is None:
        return ()
    corners = cv2.boxPoints((centre, size, angle))
    edges = np.roll(corners, 1, axis=0) - corners
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))] / long
    dips = contour[defects[:, 0, 2], 0] - centre
    central = (defects[:, 0, 3] >= 256 * 0.05 * short) & (abs(dips @ axis) < 0.2 * long)
    across = dips[central] @ np.array([-axis[1], axis[0]])
    if not (np.any(across > 0.2 * short) and np.any(across < -0.2 * short)):
        return ()

    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, -1, offset=(-x, -y))
    points = cv2.findNonZero(mask)[:, 0]
    side = (points + (x, y) - centre) @ axis > 0
    halves = []
    for pixels in (points[side], points[~side]):
        mask.fill(0)
        mask[pixels[:, 1], pixels[:, 0]] = 1
        parts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
        if len(parts) != 1:
            return ()
        # 分割线并非真实物体边界。仅估算图上的两个位置，绝不返回运动用 Cube。
        try:
            cube = _fit(camera, parts[0], max_fit_px=2.25)
        except ValueError:
            return ()
        if cube is None or rim.clearance(cube.top_mm) < SIDE_MM / 2:
            return ()
        halves.append(cube)
    gap = np.linalg.norm(halves[0].top_mm[:2] - halves[1].top_mm[:2])
    if not 0.9 * SIDE_MM <= gap <= 1.4 * SIDE_MM:
        return ()
    return tuple((round(float(c.pixel[0])), round(float(c.pixel[1]))) for c in halves)


def weak_occupancy(
    gray: np.ndarray, mask: np.ndarray, threshold: float, explained: np.ndarray
) -> list[tuple[int, int, int, int]]:
    """只认可已由单块或组合模型解释的轮廓，不能按深色像素总数消警。"""
    unknown = []
    # 全图候选可能因粘连或形状不符被拒；较浅的黑块又可能高于盒内的严格阈值。
    # 只标记未解释的深色占用，不以宽松阈值增加可抓取目标。
    loose = np.clip(0.72 * np.median(gray[::4, ::4]), 55, 115)
    if loose > threshold:
        possible = mask & (gray < loose)
        for contour in cv2.findContours(possible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if cv2.contourArea(contour) < 100 or min(w, h) < 6:
                continue
            # 盒壁或底部阴影包住已解释目标，不能将整片阴影当作新增方块。
            region = np.zeros((h, w), np.uint8)
            cv2.drawContours(region, [contour], 0, 1, -1, offset=(-x, -y))
            verified = region & explained[y : y + h, x : x + w]
            if verified.any():
                # 允许围绕已确认物体的薄阴影，仍检查周围是否有足够容纳另一块的未解释区域。
                residual = region & (verified == 0) & possible[y : y + h, x : x + w]
                distance = cv2.distanceTransform(np.pad(residual, 1), cv2.DIST_C, 3)
                if distance.max() < 8:
                    continue
            unknown.append((x, y, w, h))
    return unknown


def blue_background(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """只排除框内与大面积蓝底一致的像素，阴影、低色差和反光暗块继续检查。"""
    # 主摄 BGR 8 位原图。只用色相会把低亮度黑块上的微弱蓝偏误认为蓝底。
    b, g, r = cv2.split(cv2.medianBlur(image, 3))
    contrast = cv2.subtract(b, cv2.max(g, r))
    inside = mask != 0
    blue = inside & (contrast >= 20) & (contrast >= b * 0.32)
    if np.count_nonzero(blue) <= np.count_nonzero(inside) * 0.5:
        return None
    return blue


def inspect(
    camera: TopCalibration, image: np.ndarray, rim: Rim, known: list[Cube]
) -> tuple[list[Cube], tuple[Unresolved, ...]]:
    """仅补充框口内部独立单块。保留原检测结果，避免框外阈值变化和重复计数。"""
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 3)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(rim.pixels).astype(np.int32), 1)
    # 取偏亮的盒底作为背景，抑制盒壁阴影。多块占据中心时不依赖全图曝光。
    threshold = float(np.clip(0.45 * np.percentile(gray[mask != 0], 65), 45, 92))
    blue = blue_background(image, mask) if rim.blue else None
    if blue is not None:
        # 两级分割和实心度校验共用同一张局部工作图，原始画面及框外灰度不变。
        gray[blue] = 255
    dark = mask & (gray < threshold)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quad = rim.pixels.astype(np.float32)
    extra, unknown = [], []
    explained = np.zeros_like(mask)
    for contour in contours:
        area = cv2.contourArea(contour)
        # 直接度量到亚像素边线的垂距。方形腐蚀核会在斜边上把 2 px 变成近 2.83 px。
        touches = any(cv2.pointPolygonTest(quad, tuple(map(float, pt)), True) <= 2 for pt in contour[:, 0])
        if area < 120 or min(cv2.minAreaRect(contour)[1]) < 7:
            if touches and area >= 60:
                unknown.append(Unresolved(cv2.boundingRect(contour)))
            continue
        box = cv2.boundingRect(contour)
        matches = [c for c in known if cv2.pointPolygonTest(contour, tuple(map(float, c.pixel)), True) >= -2]
        if len(matches) == 1 and not touches and area <= 1350 and max(cv2.minAreaRect(contour)[1]) <= 48:
            cv2.drawContours(explained, [contour], 0, 1, -1)
            continue
        if len(matches) in (2, 3) and not touches:
            # 已联合拟合的多块仍需解释整片暗区。
            from . import box_review as br

            x, y, w, h = box
            origin = np.array([x - 10, y - 10])
            mask_fit = np.zeros((h + 20, w + 20), np.uint8)
            cv2.drawContours(mask_fit, [contour], 0, 1, -1, offset=tuple(-origin))
            if br._model_match(
                camera, np.array([c.top_mm[:2] for c in matches]), origin, mask_fit, min_iou=0.85
            ):
                cv2.drawContours(explained, [contour], 0, 1, -1)
                continue
        if not touches and not matches:
            cube = fit_contour(camera, contour, gray, threshold)
            if (
                cube is not None
                and rim.clearance(cube.top_mm) >= SIDE_MM / 2
                and all(
                    np.linalg.norm(cube.top_mm[:2] - c.top_mm[:2]) >= SIDE_MM * 0.8 for c in known + extra
                )
            ):
                cv2.drawContours(explained, [contour], 0, 1, -1)
                extra.append(cube)
                continue
        pair = () if touches or matches else _pair(camera, rim, contour)
        unknown.append(Unresolved(box, pair))
    for box in weak_occupancy(gray, mask, threshold, explained):
        if not any(item.box_px == box for item in unknown):
            unknown.append(Unresolved(box))
    return extra, tuple(unknown)


def summarize(bursts: list[tuple[Unresolved, ...]]) -> tuple[Unresolved, ...]:
    """任一帧疑似占用就保留警告。每帧区域一一对应才显示双块估计。"""
    reference = max(bursts, key=len, default=())
    if not reference:
        return ()
    boxes = np.array([r.box_px for r in reference])
    for row in bursts:
        if len(row) != len(reference) or not all(r.pair_px for r in row):
            break
        other = np.array([r.box_px for r in row])
        near = np.max(np.abs(boxes[:, None] - other), axis=2) <= 4
        if not (np.all(near.sum(0) == 1) and np.all(near.sum(1) == 1)):
            break
    else:
        return reference
    return tuple(Unresolved(r.box_px) for r in reference)
