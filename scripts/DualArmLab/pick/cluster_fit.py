"""多块相贴时只拟合可见外轮廓。假设各块均直立、同高、无叠放。"""

from __future__ import annotations

import cv2
import numpy as np

from ..hover_vision import DEFAULT_FIT_PX, SIDE_MM, Cube, fit_contour
from . import rim_check as rc


def _models(camera, xy, angle, origin, shape):
    # 分别投影各块的上下两面。方块之间允许投影重合，桌面上的实体不能互相穿透。
    z = camera.table_d_m * 1000
    rot = np.stack((np.cos(angle), np.sin(angle), -np.sin(angle), np.cos(angle)), axis=1).reshape(-1, 2, 2)
    corners = (np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) * (SIDE_MM / 2)) @ rot + xy[
        :, None, :
    ]
    projected = np.concatenate(
        [rc.project(camera, corners, z), rc.project(camera, corners, z + SIDE_MM)], axis=1
    )
    masks = np.zeros((len(xy), *shape), np.uint8)
    for mask, pts in zip(masks, np.rint(projected - origin).astype(np.int32), strict=True):
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
    return corners.astype(np.float32), masks


def _optimize(camera, initial, origin, mask):
    # 对每个候选依次细化平面位移（毫米）和旋转（度），按整组轮廓计算误差。
    n = len(initial)
    xy = initial.copy()
    yaw = np.zeros(n)
    models = np.zeros((n, *mask.shape), np.uint8)
    polygons = np.zeros((n, 4, 2), np.float32)
    for step, degrees in [(0, 5), (1.5, 5), (0.65, 2), (0.3, 1)]:
        shifts = np.array([[0.0, 0.0]]) if not step else np.indices((3, 3)).reshape(2, -1).T * step - step
        angles = np.arange(0, 90, 5) if not step else np.arange(-3, 4) * degrees
        for i in range(n):
            trial = xy[i] + np.repeat(shifts, len(angles), axis=0)
            rot = yaw[i] + np.deg2rad(np.tile(angles, len(shifts)))
            polys, bank = _models(camera, trial, rot, origin, mask.shape)
            others = np.delete(models, i, axis=0).max(0)
            error = ((bank | others) ^ mask).sum((1, 2), dtype=np.int32).astype(float)
            for j, other in enumerate(polygons):
                if i != j and step:
                    error += np.array([cv2.intersectConvexConvex(other, p)[0] for p in polys]) * 2
            idx = np.argmin(error)
            models[i] = bank[idx]
            xy[i] = trial[idx]
            polygons[i] = polys[idx]
            yaw[i] = rot[idx]
    return xy, polygons, models


def _boundary(mask):
    return mask - cv2.erode(mask, np.ones((3, 3), np.uint8))


def _silhouette(mask):
    # 只在外轮廓测距时忽略封闭细缝，IoU 和覆盖率始终使用未填充的掩膜。
    filled = np.zeros_like(mask)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled


def _quality(observed, models):
    union = models.max(0)
    iou = (observed & union).sum() / (observed | union).sum()
    filled = _silhouette(observed)
    holes = filled - observed
    if holes.sum() > 0.04 * filled.sum() or cv2.distanceTransform(holes, cv2.DIST_L2, 5).max() > 2:
        return 0, []
    edge = _boundary(filled)
    outline = _boundary(_silhouette(union))
    to_image = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
    to_model = cv2.distanceTransform(1 - outline, cv2.DIST_L2, 5)
    residuals = []
    for model in models:
        visible = outline & model
        near = cv2.dilate(model, np.ones((7, 7), np.uint8)) & edge
        both = np.r_[to_image[visible != 0], to_model[near != 0]]
        if not model.any() or not _boundary(model).any():
            return 0, []
        residuals.append(
            (
                float(np.sqrt(np.mean(both**2))) if both.size else np.inf,
                float((model & observed).sum() / model.sum()),
                float(visible.sum() / _boundary(model).sum()),
            )
        )
    return iou, residuals


def _joint_fit(camera, gray, contour, centres):
    """从两个或三个图像候选出发，重新拟合，不把复核窗口的估计直接当作坐标。"""
    x, y, w, h = cv2.boundingRect(contour)
    origin = np.array([x - 12, y - 12])
    mask = np.zeros((h + 24, w + 24), np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, -1, offset=tuple(-origin))
    mask[12 : 12 + h, 12 : 12 + w] &= gray[y : y + h, x : x + w] < 60
    # 打印纹理的亮线可能略高于分割阈值。只补封闭、仍显著暗于背景的单像素细线。
    dark_limit = min(85, 0.55 * np.median(gray[::5, ::5]))
    if dark_limit > 60:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        thin = closed & _silhouette(mask)
        mask[12 : 12 + h, 12 : 12 + w] |= thin[12 : 12 + h, 12 : 12 + w] & (
            gray[y : y + h, x : x + w] < dark_limit
        )
    guesses = rc.plane(camera, np.asarray(centres), SIDE_MM / 2)
    xy, polys, models = _optimize(camera, guesses, origin, mask)
    # 仅容许亚毫米级的边缘量化误差；重叠、叠放、位置漂移均不确认。
    if np.max(np.linalg.norm(xy - guesses, axis=1)) > 3:
        return []
    for i, a in enumerate(polys):
        for j, b in enumerate(polys[:i]):
            if (
                cv2.intersectConvexConvex(a, b)[0] > 0.04 * SIDE_MM**2
                or np.linalg.norm(xy[i] - xy[j]) < SIDE_MM - 1
            ):
                return []
    iou, metrics = _quality(mask, models)
    if (
        len(metrics) != len(centres)
        or iou < 0.90
        or any(not (rms < 1.25 and coverage >= 0.90 and visible >= 0.5) for rms, coverage, visible in metrics)
    ):
        return []
    z = camera.table_d_m * 1000 + SIDE_MM
    tops = rc.project(camera, xy, z)
    return [
        Cube(np.r_[pos, z], pixel, quality[0]) for pos, pixel, quality in zip(xy, tops, metrics, strict=True)
    ]


def _refit_pair(camera, gray, contour, seeds):
    """用实际前景像素的两个质心重新初始化，仍要通过全部联合拟合检查。"""
    x, y, w, h = cv2.boundingRect(contour)
    part = np.zeros((h, w), np.uint8)
    cv2.drawContours(part, [contour], 0, 1, -1, offset=(-x, -y))
    part &= gray[y : y + h, x : x + w] < 60
    pixels = cv2.findNonZero(part)
    if pixels is None:
        return []
    points = pixels[:, 0] + [x, y]
    initial = np.array(seeds)
    for _ in range(5):
        first = (points - initial.mean(0)) @ (initial[0] - initial[1]) > 0
        if not 0.34 < first.mean() < 0.66:
            return []
        initial = np.array([points[first].mean(0), points[~first].mean(0)])
    return _joint_fit(camera, gray, contour, initial)


def recover(
    camera, image, rim, known, *, inside_only=False, outside_only=False, outside_fit_px: float = DEFAULT_FIT_PX
):
    """弱光下二次分割。只采用整图中未被框沿截断的轮廓，不从裁切后的区域估计完整形状。"""
    from . import box_review as br

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quad = rim.pixels.astype(np.float32)
    extra = []
    unresolved = []
    for contour in cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (
            not 270 <= area <= 3100
            or min(w, h) < 12
            or max(w, h) > 100
            or min(x, y) < 3
            or x + w >= 637
            or y + h >= 477
        ):
            continue
        # 跳过已经确认的单块。粘连时不以一个覆盖不全的旧中心代替整组。
        old = [c for c in known if cv2.pointPolygonTest(contour, tuple(map(float, c.pixel)), True) >= -2]
        if old:
            continue
        inside = all(cv2.pointPolygonTest(quad, tuple(map(float, pt)), True) > 2 for pt in contour[:, 0])
        if inside and outside_only:
            continue
        if not inside and (inside_only or not br._separate(contour, rim)):
            continue
        single = fit_contour(
            camera, contour, gray, 60, max_fit_px=DEFAULT_FIT_PX if inside else outside_fit_px
        )
        group = [single] if single is not None else []
        # 近似实心长条可能有两个小缺口，只允许作为待复核占用。
        if not group and area < 0.94 * cv2.contourArea(cv2.convexHull(contour)):
            group = br._outside_pair(camera, gray, contour)
            if group and np.linalg.norm(group[0].top_mm - group[1].top_mm) < SIDE_MM - 1:
                group = []
            seeds = br._cluster(camera, gray, contour) if not group else []
            if seeds:
                group = _joint_fit(camera, gray, contour, seeds)
                if not group and len(seeds) == 2:
                    group = _refit_pair(camera, gray, contour, seeds)
                if not group and not inside:
                    unresolved.append((x, y, w, h))
        for c in group:
            gap = rim.clearance(c.top_mm)
            if (inside and gap < SIDE_MM / 2) or (not inside and gap >= -SIDE_MM):
                raise ValueError("方块与框边过近，无法确认在框内还是框外")
            if any(np.linalg.norm(c.top_mm[:2] - v.top_mm[:2]) < SIDE_MM * 0.8 for v in known + extra):
                raise ValueError("方块重复或遮挡，无法确认数量")
            extra.append(c)
    if not inside_only:
        boxes = outside_obstacles(image, [*known, *extra], [rim])
        unresolved = sorted(set(unresolved) | boxes)
    return extra, unresolved


def outside_obstacles(image: np.ndarray, known: list, rims: list) -> set[tuple[int, int, int, int]]:
    """保留没有单块或联合拟合结果的实心轮廓。没有接缝也不能当空地。"""
    from .box_review import _separate

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = (gray < 60).astype(np.uint8)
    boxes = set()
    for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area < 270 or min(w, h) < 12 or min(x, y) < 3 or x + w >= 637 or y + h >= 477:
            continue
        # 超出组合拟合尺寸的稀疏长轮廓通常来自支架或线缆。仍保留实心长条。
        if (area > 3100 or max(w, h) > 100) and area < 0.5 * w * h:
            continue
        if any(not _separate(contour, rim) for rim in rims):
            continue
        hits = [c for c in known if cv2.pointPolygonTest(contour, tuple(map(float, c.pixel)), True) >= -2]
        if hits and area <= 1350 * len(hits) and max(w, h) <= 48 * len(hits):
            continue
        # 排除线缆等窄条。只量该连通轮廓的实际暗像素，不填平空洞。
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [contour], 0, 1, -1, offset=(-x, -y))
        solid = region & dark[y : y + h, x : x + w]
        if cv2.distanceTransform(np.pad(solid, 1), cv2.DIST_L2, 5).max() >= 6:
            boxes.add((x, y, w, h))
    return boxes
