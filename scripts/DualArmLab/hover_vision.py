"""固定主摄下的 20 mm 黑方块。悬停仍严格要求单目标，选块可单独读取全部候选。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .interface import IMAGE_SHAPE

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .vision_calibration import TopCalibration

SIDE_MM = 20.0
FRAMES = 6
DEFAULT_FIT_PX = 1.25
MAX_YAW_SPREAD_DEG = 5.0
_ANGLES = np.deg2rad(np.arange(0, 360, 5))
_NORMALS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])


@dataclass(frozen=True)
class Cube:
    top_mm: np.ndarray
    pixel: np.ndarray
    fit_px: float
    # 底座 XY 平面的一条边相对 +X 的角度，模 90°。缺少可信方向时仍可用于位置检查。
    yaw_deg: float | None = None


def square_yaw(deg: float) -> float:
    """将方块边方向或两个方向的差值折回 [-45°, 45°)。"""
    return float((deg + 45.0) % 90.0 - 45.0)


def stable_yaw(hits: Sequence[Cube]) -> float | None:
    """六帧必须都有方向。先按首帧展开，避免 +44° 和 −44° 的中值落到零。"""
    if len(hits) != FRAMES:
        return None
    angles = np.asarray([c.yaw_deg for c in hits], dtype=float)
    if not np.isfinite(angles).all():
        return None
    offsets = [square_yaw(v - angles[0]) for v in angles]
    if np.ptp(offsets) > MAX_YAW_SPREAD_DEG:
        return None
    return square_yaw(angles[0] + np.median(offsets))


def _fit(
    camera: TopCalibration, contour: np.ndarray, bottom_mm: float = 0.0, *, max_fit_px: float = DEFAULT_FIT_PX
) -> Cube | None:
    """在桌面平面内求中心和偏航。以轮廓最外侧像素的外边界近似实际边界。"""
    k = camera.intrinsics
    inverse = np.linalg.inv(camera.t_base_camera)
    rotation = cv2.Rodrigues(inverse[:3, :3])[0]
    table_z = camera.table_d_m * 1000 + bottom_mm

    def project(xyz: np.ndarray) -> np.ndarray:
        return cv2.projectPoints(xyz.reshape(-1, 3), rotation, inverse[:3, 3] * 1000, k.matrix, k.distortion)[
            0
        ].reshape(-1, 2)

    def centre(uv: object) -> np.ndarray:
        return camera.pixel_to_base(uv, height_mm=bottom_mm + SIDE_MM / 2, image_wh=k.image_wh)[:2] * 1000

    xy = centre(cv2.minAreaRect(contour)[0])
    silhouette = np.max(contour.reshape(-1, 2) @ _NORMALS, axis=0) + 0.43
    angles = np.arange(-45.0, 45.0)
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (SIDE_MM / 2)
    for _ in range(4):
        a = np.deg2rad(angles)
        rot = np.stack([np.cos(a), np.sin(a), -np.sin(a), np.cos(a)], axis=1).reshape(-1, 2, 2)
        vertices = np.empty((len(angles), 8, 3))
        vertices[:, :, :2] = np.tile(square @ rot + xy, (1, 2, 1))
        vertices[:, :4, 2] = table_z
        vertices[:, 4:, 2] = table_z + SIDE_MM
        projections = project(vertices).reshape(-1, 8, 2)
        diff = silhouette - np.max(projections @ _NORMALS, axis=1)
        best = int(np.argmin(np.mean(diff**2, axis=1)))
        shift = 2 * (_NORMALS @ diff[best]) / _NORMALS.shape[1]
        middle = project(np.array([*xy, table_z + SIDE_MM / 2]))[0]
        xy = centre(middle + shift)
        angles = angles[best] + np.arange(-1, 1.01, 0.2)
    outline = vertices[best].copy()
    outline[:, :2] += xy - outline[:, :2].mean(axis=0)
    pixels = project(outline)
    error = float(np.sqrt(np.mean((np.max(pixels @ _NORMALS, axis=0) - silhouette) ** 2)))
    area = cv2.contourArea(cv2.convexHull(pixels.astype(np.float32)))
    if not (error < max_fit_px and area > 0 and 0.75 < cv2.contourArea(contour) / area < 1.08):
        return None
    top = np.array([*xy, table_z + SIDE_MM])
    # angles 已更新为下一轮的搜索网格，保留最终轮廓在基座系的真实边方向。
    dx, dy = outline[1, :2] - outline[0, :2]
    return Cube(top, project(top)[0], error, square_yaw(np.degrees(np.arctan2(dy, dx))))


def candidates(
    camera: TopCalibration,
    image: np.ndarray,
    *,
    bottom_mm: float = 0.0,
    max_fit_px: float = DEFAULT_FIT_PX,
) -> list[Cube]:
    """返回当前帧完整候选。bottom_mm 仅用于检验已知高度假设，不推断深度。"""
    if camera.intrinsics.image_wh != (640, 480) or image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
        raise ValueError("请使用主摄原始 640 × 480 BGR 帧")
    if not np.allclose(camera.normal, [0, 0, 1], atol=1e-6):
        raise ValueError("当前悬停规划仅支持与底座 XY 平行的桌面")
    height = (camera.t_base_camera[2, 3] - camera.table_d_m) * 1000 - SIDE_MM
    if not 0 <= bottom_mm < height:
        raise ValueError("方块高度超出主摄可见平面")
    # 提起后轮廓会放大。只调整预筛的面积和边长，仍要求八角点投影拟合通过。
    scale = height / (height - bottom_mm)
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 3)
    # 白桌占画面大多数，随曝光调整暗部阈值，避免丢掉比顶面亮的侧壁。
    threshold = np.clip(0.72 * np.median(gray[::4, ::4]), 55, 115)
    contours, _ = cv2.findContours(
        (gray < threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    hits = []
    for p in contours:
        cube = fit_contour(
            camera, p, gray, threshold, bottom_mm=bottom_mm, scale=scale, max_fit_px=max_fit_px
        )
        if cube is not None:
            hits.append(cube)
    return hits


def fit_contour(
    camera: TopCalibration,
    p: np.ndarray,
    gray: np.ndarray,
    threshold: float,
    *,
    bottom_mm: float = 0.0,
    scale: float = 1.0,
    max_fit_px: float = DEFAULT_FIT_PX,
) -> Cube | None:
    """全图和框内局部分割共用同一套单块几何、实心度和投影误差检查。"""
    if not 270 <= cv2.contourArea(p) / scale**2 <= 1350 or (p < 3).any() or (p >= [637, 477]).any():
        return None
    size = cv2.minAreaRect(p)[1]
    if min(size) < 12 * scale or max(size) > 48 * scale:
        return None
    # 指尖挡在方块中间时，凸包可能仍与完整方块吻合。
    if cv2.contourArea(p) < 0.92 * cv2.contourArea(cv2.convexHull(p)):
        return None
    # 外轮廓本身无法区分实心方块、方环和带白色图案的定位码。
    x, y, w, h = cv2.boundingRect(p)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [p], 0, 1, cv2.FILLED, offset=(-x, -y))
    if np.mean(gray[y : y + h, x : x + w][mask != 0] < threshold) < 0.94:
        return None
    try:
        return _fit(camera, p, bottom_mm, max_fit_px=max_fit_px)
    except ValueError:
        # 例如其他暗色物体的投影落在相机标定工作区之外。
        return None


def detect(camera: TopCalibration, image: np.ndarray) -> Cube:
    """单块悬停拒绝空场和多目标，避免破坏原试停入口的约定。"""
    hits = candidates(camera, image)
    if len(hits) != 1:
        raise ValueError(f"检测到 {len(hits)} 个候选，请只保留一个完整的 20 mm 黑方块，移开标定板和遮挡")
    return hits[0]


def locate(camera: TopCalibration, frames: Iterable[np.ndarray]) -> Cube:
    hits = [detect(camera, frame) for frame in frames]
    if len(hits) != FRAMES:
        raise ValueError(f"需要连续 {FRAMES} 帧主摄原图")
    points = np.stack([item.top_mm for item in hits])
    if np.max(np.linalg.norm(points[:, None] - points[None, :], axis=2)) > 2:
        raise ValueError("方块位置波动超过 2 mm，请等方块和相机停稳")
    return Cube(
        np.median(points, axis=0),
        np.median([item.pixel for item in hits], axis=0),
        max(item.fit_px for item in hits),
        stable_yaw(hits),
    )
