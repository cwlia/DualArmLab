"""只读框口复核。整图找黑块被框沿截断的位置，不向运动控制提供外参或计数。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from time import monotonic

import cv2
import numpy as np

from ..hover_vision import Cube, candidates, fit_contour
from . import interior, rim_check as rc
from .scene import Rim, _align, blue_rim

GRID = np.indices((161, 161))[::-1].transpose(1, 2, 0) - 80


def _edges(strip, span, extent, chroma=None, *, max_gap=7, center_weight=0.11):
    """先用亮色像素拟合框沿。深色区域只能复核遮挡，不参与框位打分。"""
    r = round(extent * 0.36)
    gray = strip[:, 80 - r : 81 + r].astype(np.float32)
    tint = None if chroma is None else chroma[:, 80 - r : 81 + r].astype(np.float32)
    responses = []
    for sign in (-1, 1):
        # 偏移单位为 mm。未用框内 mask，避免裁剪产生人为边缘。
        idx = 80 + sign * (round(span / 2) + np.arange(-17, 18))
        before = gray[idx - sign * 2]
        after = gray[idx + sign * 2]
        step = after - before
        normal = (before > 75) & (after > 75)
        white = np.abs((np.clip(step, -24, 24) * normal).mean(1))
        # 白色塑料与白桌的亮度很接近，蓝红通道差提供第二条独立线索。
        if tint is not None:
            change = tint[idx - sign * 2] - tint[idx + sign * 2]
            white += 0.85 * np.abs((np.clip(change, -18, 18) * normal).mean(1))
        responses.append((idx - 80, np.minimum(white, 23)))
    (left, a), (right, b) = responses
    gap = np.abs(right - left[:, None] - span)
    penalty = 0.95 * gap + center_weight * abs(left[:, None] + right)
    scores = a[:, None] + b - penalty
    scores[(gap > max_gap) | (a[:, None] < 2.0) | (b < 2.0)] = -np.inf
    i, j = np.unravel_index(scores.argmax(), scores.shape)

    def interrupted(pos: int, sign: int) -> bool:
        # 仅复核已选中的框沿。连续暗段须与框沿重合，或在窄白沿另一侧再次露出。
        k = 80 + pos
        inner, outer = gray[k - 2 * sign], gray[k + 2 * sign]
        support = (inner > 75) & (outer > 75) & (np.abs(inner - outer) >= 4)
        if support.sum() < 8:
            return False
        dark = (inner < 64) & (gray[k - 5 * sign] < 69) & (outer > 96)
        behind = (gray[k - 6 * sign] < 64) & (gray[k - 8 * sign] < 69) & (inner > 96) & (gray[k] > 96)
        sliver = (gray[k + np.arange(-2, 3) * sign] < 70).any(0)
        for segment in (dark, behind & sliver):
            if segment.sum() < 7:
                continue
            run = cv2.morphologyEx(segment[None].astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 7), np.uint8))
            ids = np.flatnonzero(run)
            if len(ids) >= 7 and support[: ids[0]].sum() >= 3 and support[ids[-1] + 1 :].sum() >= 3:
                return True
        return False

    flags = (
        (interrupted(left[i], -1), interrupted(right[j], 1)) if np.isfinite(scores[i, j]) else (False, False)
    )
    return scores[i, j], left[i], right[j], flags


def _support(gray, pixels):
    """检查每条边是否有足够多的同向亮度变化，过滤零散的支架和线缆。"""
    marks = []
    for a, b in zip(pixels, np.roll(pixels, -1, axis=0), strict=True):
        d = b - a
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        grid = a + np.linspace(0.14, 0.86, 36)[:, None, None] * d + np.arange(-5, 6)[:, None] * normal
        sample = cv2.remap(
            gray, grid.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype(float)
        delta = sample[:, 4:] - sample[:, :-4]
        marks.append(max((delta >= 4).mean(0).max(), (delta <= -4).mean(0).max()))
    return min(marks) >= 0.34 and np.mean(marks) >= 0.70


def _gripper_plate(gray: np.ndarray, pixels: np.ndarray) -> bool:
    """白色夹爪安装板有成簇的小孔，遇到这种结构时不采用该框。"""
    x, y, w, h = cv2.boundingRect(pixels.astype(np.float32))
    roi = gray[y : y + h, x : x + w]
    _, _, stats, centres = cv2.connectedComponentsWithStats((roi < 75).astype(np.uint8))
    holes = []
    for (u, v, width, height, area), p in zip(stats[1:], centres[1:], strict=True):
        if not (min(width, height) >= 3 and max(width, height) <= 11 and 8 <= area <= 90):
            continue
        if cv2.pointPolygonTest(pixels.astype(np.float32), tuple(p + [x, y]), True) < 5:
            continue
        margin = roi[max(0, v - 2) : v + height + 2, max(0, u - 2) : u + width + 2]
        if np.mean(margin >= 110) > 0.45:
            holes.append(p)
    return len(holes) >= 4 and any(
        np.count_nonzero(np.linalg.norm(holes - p, axis=1) < 40) >= 4 for p in holes
    )


def _pale_pairs(camera, gray, height):
    """合并原图和增强图的浅色边，避免单个错误候选挡住真正的框口。"""
    detector = cv2.createLineSegmentDetector()
    lines = []
    for view in (gray, cv2.createCLAHE(clipLimit=4).apply(gray), cv2.equalizeHist(gray)):
        raw = detector.detect(view)[0]
        if raw is None:
            continue
        for a, b in raw.reshape(-1, 2, 2):
            delta = b - a
            length = np.linalg.norm(delta)
            if (
                not 30 <= length <= 175
                or np.any(np.minimum(a, b) < 1)
                or np.any(np.maximum(a, b) >= [639, 479])
            ):
                continue
            normal = np.array([-delta[1], delta[0]]) / length
            coords = a + np.linspace(0.12, 0.88, 9)[:, None] * delta
            sample = np.rint(coords[:, None, :] + np.array([-3.0, 3.0])[:, None] * normal).astype(int)
            if (sample < 0).any() or (sample >= gray.shape[::-1]).any():
                continue
            levels = gray[sample[:, :, 1], sample[:, :, 0]].astype(float)
            step = np.median(levels[:, 1] - levels[:, 0])
            if (levels.min(axis=1) > 85).sum() >= 6 and 3 <= abs(step) < 55:
                lines.append((a, b))
    if len(lines) < 2:
        return
    pts = rc.plane(camera, np.array(lines).reshape(-1, 2), height).reshape(-1, 2, 2)
    delta = pts[:, 1] - pts[:, 0]
    length = np.linalg.norm(delta, axis=1)
    axes = delta / length[:, None]
    centres = pts.mean(axis=1)
    proposals = []
    for i, axis in enumerate(axes):
        for j in range(i):
            cos = axis @ axes[j]
            if abs(cos) < 0.984:
                continue
            v = axis + np.sign(cos) * axes[j]
            v /= np.linalg.norm(v)
            offset = centres[i] - centres[j]
            gap = abs(offset @ [v[1], -v[0]])
            along = abs(offset @ v)
            mismatch = min(abs(gap - s) for s in rc.RIM_PRIOR_MM)
            if mismatch <= 8 and along < 53:
                cost = mismatch + 0.13 * along - 0.07 * (length[i] + length[j])
                proposals.append((cost, (centres[i] + centres[j]) / 2, v))
    attempted = []
    for _, centre, axis in sorted(proposals, key=lambda item: item[0]):
        if any(
            np.linalg.norm(centre - prev) < 4 and abs(axis @ direction) > 0.995
            for prev, direction in attempted
        ):
            continue
        attempted.append((centre, axis))
        yield centre, axis
        if len(attempted) >= 8:
            break


def _wall_score(camera: rc.TopCalibration, image: np.ndarray, rim: Rim) -> float:
    """比较上沿朝盒底投影方向与反向的色差，减少错选下沿和投影。"""
    top = rim.pixels
    base = rc.project(camera, rim.xy, camera.table_d_m * 1000)
    t = np.linspace(0.16, 0.84, 28)[None, :, None]
    a = top[:, None] * (1 - t) + np.roll(top, -1, axis=0)[:, None] * t
    b = base[:, None] * (1 - t) + np.roll(base, -1, axis=0)[:, None] * t
    u = a[:, None] + np.array([-0.28, -0.14, 0.15, 0.4])[None, :, None, None] * (b - a)[:, None]
    raw = (
        cv2.remap(
            image,
            u.reshape(-1, 28, 2).astype("float32"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(4, 4, 28, 3)
        .astype(float)
    )
    tint = raw[:, :, :, 0] - raw[:, :, :, 2]
    change = tint[:, 2:].mean(1) - tint[:, :2].mean(1)
    return float(np.clip(np.median(change, axis=1), -10, 10).sum())


def refine(camera, image, height, guide=None, *, strict=False, centered=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    seen, blue = blue_rim(camera, image, height, None if guide is None else guide.pixels)
    if seen:
        if blue is None or strict:
            return None  # strict 专用于白框的侧壁评分。
        return blue, (False,) * 4, 0.0
    # 欠曝时先提亮供直线搜索和截断判断，不更改原图。
    brightness = float(np.median(gray[::5, ::5]))
    if 40 < brightness < 140:
        gray = cv2.convertScaleAbs(gray, alpha=min(1.65, 165 / brightness))
    tint = cv2.subtract(image[:, :, 0], image[:, :, 2], dtype=cv2.CV_16S)
    if guide is None:

        def seeds():
            for view in (gray, cv2.GaussianBlur(gray, (3, 3), 1)):
                seed = rc.guide(camera, view, height, rc.RIM_PRIOR_MM)
                if seed is not None:
                    yield seed
            yield from _pale_pairs(camera, gray, height)

        best = None
        score = -np.inf
        for index, (centre, axis) in enumerate(seeds()):
            result = _search(
                camera, gray, height, centre, axis, tracking=False, tint=tint, image=image, strict=strict
            )
            if result is None:
                continue
            value = result[2] + 1.25 * _wall_score(camera, image, result[0])
            if value > score:
                best, score = result, value
            if score > 103 and index >= 1:
                break
        return best
    centre = guide.xy.mean(axis=0)
    diffs = np.roll(guide.xy, -1, axis=0) - guide.xy
    edge = diffs[np.argmax(np.linalg.norm(diffs, axis=1))]
    axis = edge / np.linalg.norm(edge)
    return _search(
        camera,
        gray,
        height,
        centre,
        axis,
        tracking=True,
        tint=tint,
        image=image if strict else None,
        strict=strict,
        centered=centered,
    )


def _search(
    camera, gray, height, centre, axis, tracking, tint=None, image=None, strict=False, centered=False
):
    basis = np.array([[axis[1], -axis[0]], axis])
    uv = rc.project(camera, GRID @ basis + centre, height + camera.table_d_m * 1000).astype(np.float32)
    patch = cv2.remap(gray, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    chroma = (
        cv2.remap(tint, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if tint is not None
        else np.zeros_like(patch)
    )
    winners = {}
    angles = range(-3, 4) if tracking else range(-8, 9)
    if tracking and strict:
        angles = np.arange(-4, 4.1, 0.25 if centered else 0.5)
    short, long = rc.RIM_PRIOR_MM
    for angle in angles:
        m = cv2.getRotationMatrix2D((80, 80), angle, 1)
        rotated = cv2.warpAffine(patch, m, (161, 161), borderMode=cv2.BORDER_REPLICATE)
        rotated_tint = cv2.warpAffine(chroma, m, (161, 161), borderMode=cv2.BORDER_REPLICATE)
        for swap in [False] if tracking else [False, True]:
            v = rotated.T if swap else rotated
            t = rotated_tint.T if swap else rotated_tint
            limit = 5 if strict or tracking else 7
            penalty = 0.85 if centered else 0.11
            a, b = (
                _edges(v.T, short, long, t.T, max_gap=limit, center_weight=penalty),
                _edges(v, long, short, t, max_gap=limit, center_weight=penalty),
            )
            score = a[0] + b[0] - abs(angle) * 0.12
            key = (swap, angle) if strict else swap
            if score <= (winners[key][2] if key in winners else 30) or min(a[0], b[0]) < 11:
                continue
            rect = np.array([[a[1], b[1]], [a[2], b[1]], [a[2], b[2]], [a[1], b[2]]])
            if swap:
                rect = rect[:, ::-1]
            xy = rect @ m[:, :2] @ basis + centre
            px = rc.project(camera, xy, height + camera.table_d_m * 1000)
            if (px < 2).any() or (px >= [638, 478]).any():
                continue
            winners[key] = Rim(px, xy, height), (b[3][0], a[3][1], b[3][1], a[3][0]), score
    if strict:
        # 多个角度有强边时，排除不满足上沿尺寸与侧壁方向的候选，再选得分最高者。
        best, value = None, -np.inf
        for hit in sorted(winners.values(), key=lambda h: -h[2]):
            r, _, score = hit
            if score < 40:
                break
            sides = sorted(np.linalg.norm(np.roll(r.xy, 1, axis=0) - r.xy, axis=1)[:2])
            if np.max(abs(np.array(sides) - rc.RIM_PRIOR_MM)) > 5:
                continue
            drift = np.linalg.norm(r.xy.mean(0) - centre) if tracking else 0
            if drift > 3:
                continue
            wall = _wall_score(camera, image, r)
            merit = score + 1.25 * wall - 2 * drift
            if wall < 8 or merit <= value:
                continue
            if _support(gray, r.pixels) and not _gripper_plate(gray, r.pixels):
                best, value = hit, merit
        return best
    # 盒子旋转后两组长短边都可能成立，比较上沿证据后再选方向。
    valid = [
        hit
        for hit in winners.values()
        if _support(gray, hit[0].pixels) and not _gripper_plate(gray, hit[0].pixels)
    ]
    if not valid:
        return None
    if image is None or len(valid) == 1:
        return valid[0]
    return max(valid, key=lambda hit: hit[2] + 1.25 * _wall_score(camera, image, hit[0]))


def refit_series(camera, frames, height):
    """中值图只确定搜索范围。每帧须独立通过四边、尺寸、色差和安装板排除检查。"""
    if len(frames) < 2 or all(np.array_equal(frames[0], f) for f in frames[1:]):
        return []
    thumbs = [_thumbnail(f) for f in frames]
    if any(_moving(a, b) for a, b in zip(thumbs, thumbs[1:], strict=False)):
        return []
    median = np.median(frames, axis=0).astype(np.uint8)
    seed = refine(camera, median, height, strict=True)
    if seed is None:
        return []
    guide = seed[0]
    edge = guide.xy[1] - guide.xy[0]
    u = edge / np.linalg.norm(edge)
    v = np.array([-u[1], u[0]])
    # 透视校正用 1 mm 网格。半格移位重新采样，避免真实边沿落在两个格点之间。
    samples = []
    offsets = (np.zeros(2), 0.5 * (u + v), 0.5 * u, 0.5 * v)
    for frame in frames:
        current = None
        # 首轮优先对比度，歧义时再加入距引导中心的惩罚。仍须通过完全相同的边缘检查。
        for centered, delta in product((False, True), offsets):
            fit = refine(
                camera, frame, height, replace(guide, xy=guide.xy + delta), strict=True, centered=centered
            )
            if fit is not None and np.linalg.norm(_align(fit[0].xy, guide.xy) - guide.xy, axis=1).max() <= 4:
                current = fit[0]
                break
        samples.append(current)
    return samples


def _seam(gray, centre, axis, short):
    """沿长轴找横贯两块的明暗分界。只有长方形轮廓不足以拆分。"""
    across = np.array([-axis[1], axis[0]])
    locations = (
        centre
        + np.arange(-9, 10)[:, None, None] * axis
        + np.linspace(-0.32, 0.32, 17)[:, None] * short * across
    )
    stripe = cv2.remap(gray, locations.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    for j in range(6, 13):
        a, mid, b = (
            stripe[j - 5 : j - 2].mean(0),
            stripe[j],
            stripe[j + 3 : j + 6].mean(0),
        )
        if (
            max(
                (b - a >= 5).mean(),
                (a - b >= 5).mean(),
                (np.minimum(a, b) - mid >= 4).mean(),
            )
            >= 0.65
        ):
            return True
    return False


def _neck(points, centre, axis, short, long):
    """旋转方向不同的两块贴在一起时，寻找轮廓两侧相对的凹口。"""
    x, y, w, h = cv2.boundingRect(points)
    mask = np.zeros((h, w), np.uint8)
    mask[points[:, 0, 1] - y, points[:, 0, 0] - x] = 1
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))[0]
    if len(contours) != 1:
        return False
    contour = contours[0]
    try:
        defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
    except cv2.error:
        return False
    if defects is None:
        return False
    dips = contour[defects[:, 0, 2], 0] - centre
    central = (abs(dips @ axis) < 0.18 * long) & (defects[:, 0, 3] >= 256 * 0.09 * short)
    cross = dips[central] @ np.array([-axis[1], axis[0]])
    return bool(np.any(cross > 0.12 * short) and np.any(cross < -0.12 * short))


def _split(camera, gray, points):
    rect = cv2.minAreaRect(points)
    centre = np.array(rect[0])
    corners = cv2.boxPoints(rect)
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    short, long = sorted(rect[1])
    if short < 10 or len(points) < 0.63 * short * long:
        return []
    xy = rc.plane(camera, corners, 20)
    mm = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    if not 14 <= mm.min() <= 31:
        return []
    if mm.max() <= 32 and long < 1.52 * short:
        return [centre]
    axis = sides[lengths.argmax()] / long
    if (
        33 <= mm.max() <= 54
        and 1.45 * short <= long <= 2.55 * short
        and (_seam(gray, centre, axis, short) or _neck(points, centre, axis, short, long))
    ):
        return [centre - 0.25 * long * axis, centre + 0.25 * long * axis]
    return []


def _triad(pixels, contour):
    """紧贴的三块可能只有两个距离峰。要求三个明显凹口，并用多起点求三个紧凑区域。"""
    try:
        defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
    except cv2.error:
        return None
    if defects is None or np.count_nonzero(defects[:, 0, 3] >= 3 * 256) < 3:
        return None
    centre = pixels.mean(0)
    best, cost = None, np.inf
    for turn in np.arange(4) * np.pi / 6:
        angles = np.arange(3) * 2 * np.pi / 3 + turn
        seeds = centre + np.column_stack((np.sin(angles), np.cos(angles))) * 15
        for _ in range(10):
            dist = ((pixels[:, None] - seeds) ** 2).sum(axis=2)
            label = dist.argmin(axis=1)
            if np.bincount(label, minlength=3).min() < 0.2 * len(pixels):
                break
            new = np.array([pixels[label == i].mean(0) for i in range(3)])
            error = ((pixels - new[label]) ** 2).sum()
            if error < cost:
                best, cost = new, error
            if np.max(abs(new - seeds)) < 0.05:
                break
            seeds = new
    return best


def _cluster(camera: rc.TopCalibration, gray: np.ndarray, contour: np.ndarray) -> list[np.ndarray]:
    """在腐蚀之前复核贴靠的两三块。只凭面积或长宽比不拆分。"""
    x, y, w, h = cv2.boundingRect(contour)
    if max(w, h) > 100 or min(w, h) < 15 or not 850 <= cv2.contourArea(contour) <= 3100:
        return []
    origin = np.array([x - 10, y - 10])
    mask = np.zeros((h + 20, w + 20), np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, -1, offset=tuple(-origin))
    mask[10 : 10 + h, 10 : 10 + w] &= gray[y : y + h, x : x + w] < 60
    pixels = cv2.findNonZero(mask)[:, 0] + origin
    if len(pixels) < 0.90 * cv2.contourArea(contour):
        return []
    # 合并同一个方块上的近邻峰，防止把一个平顶重复计数。
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peaks = (distance == cv2.dilate(distance, np.ones((13, 13), np.uint8))) & (distance > 8)
    centres = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))[3][1:] + origin
    seeds = []
    for p in centres:
        if all(np.linalg.norm(p - q) >= 13 for q in seeds):
            seeds.append(p)
    guesses = []
    if len(seeds) in (2, 3):
        # 斜放的实心长条也会有多个量化峰；峰间必须出现可见的收窄。
        distinct = set()
        for i, a in enumerate(seeds):
            for j, b in enumerate(seeds[:i]):
                line = np.rint(np.linspace(a, b, 25) - origin).astype(int)
                radii = distance[line[:, 1], line[:, 0]]
                if radii.min() <= 0.93 * min(radii[0], radii[-1]):
                    distinct.update((i, j))
        # 侧视时距离峰间可能很浅。轮廓上两处明显凹口也能佐证贴靠。
        notched = False
        if len(seeds) == 2 and len(distinct) < 2:
            try:
                dips = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
            except cv2.error:
                dips = None
            notched = dips is not None and np.count_nonzero(dips[:, 0, 3] >= 2 * 256) >= 2
        if len(distinct) == len(seeds) or notched:
            labels = np.argmin(np.linalg.norm(pixels[:, None] - seeds, axis=2), axis=1)
            guesses.append(np.array([pixels[labels == i].mean(0) for i in range(len(seeds))]))
    rect = cv2.minAreaRect(contour)
    short, long = sorted(rect[1])
    if short > 0 and 1.38 * short <= long <= 2.55 * short:
        sides = np.roll(cv2.boxPoints(rect), -1, axis=0) - cv2.boxPoints(rect)
        axis = sides[np.linalg.norm(sides, axis=1).argmax()] / long
        centre = np.array(rect[0])
        if (
            _seam(gray, centre, axis, short)
            or _neck(pixels.astype(np.int32)[:, None], centre, axis, short, long)
            or _fine_seam(gray, centre, axis, short)
        ):
            guesses.append(centre + np.array([[-0.25], [0.25]]) * long * axis)
    if len(pixels) >= 1400 and long <= 1.6 * short:
        triad = _triad(pixels, contour)
        if triad is not None:
            guesses.insert(0, triad)
    for guess in guesses:
        xy = rc.plane(camera, guess, 10)
        dist = np.linalg.norm(xy[:, None] - xy, axis=2) + np.eye(len(xy)) * 100
        if dist.min() < 16 or dist.min(1).max() > 32:
            continue
        if _model_match(camera, xy, origin, mask):
            return list(guess)
    return []


def _fine_seam(gray: np.ndarray, centre: np.ndarray, axis: np.ndarray, short: float) -> bool:
    """弱接缝需要同时暗于两侧且横跨大部分短边。"""
    across = np.array([-axis[1], axis[0]])
    loc = (
        centre
        + np.arange(-9, 10)[:, None, None] * axis
        + np.linspace(-0.35, 0.35, 23)[:, None] * short * across
    )
    values = cv2.remap(gray, loc.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    for j in range(6, 13):
        sides = np.minimum(values[j - 5 : j - 2].mean(0), values[j + 3 : j + 6].mean(0))
        if (sides - values[j] >= 2).mean() >= 0.60:
            return True
    return False


def blobs(camera, gray, rim):
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(rim.pixels).astype(np.int32), 1)
    threshold = np.clip(0.42 * np.percentile(gray[mask > 0], 65), 45, 84)
    dark = mask & (gray < threshold)
    points, unknown = [], []
    explained = np.zeros_like(mask)
    # 保留原始外轮廓，在腐蚀容易切断细连接时先做整组复核。
    border = mask - cv2.erode(mask, np.ones((5, 5), np.uint8))
    for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        # 先检查裁剪，避免把被掩膜切成近似正方形的残块送入分组或单块拟合。
        if np.any(border[contour[:, 0, 1], contour[:, 0, 0]]):
            if cv2.contourArea(contour) >= 60:
                unknown.append(cv2.boundingRect(contour))
            cv2.drawContours(dark, [contour], 0, 0, cv2.FILLED)
            continue
        centres = _cluster(camera, gray, contour)
        if centres:
            points.extend(centres)
            cv2.drawContours(explained, [contour], 0, 1, -1)
            cv2.drawContours(dark, [contour], 0, 0, cv2.FILLED)
    # 先切断角部窄连接，再分别恢复轮廓。避免中值模糊把细缝填满。
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.erode(dark, kernel))
    residual = dark.copy()
    for label, stat in enumerate(stats[1:], 1):
        if stat[-1] < 50:
            continue
        part = cv2.dilate((labels == label).astype(np.uint8), kernel) & dark
        pts = cv2.findNonZero(part)
        residual[part > 0] = 0
        centres = _split(camera, gray, pts)
        if centres:
            points.extend(centres)
            explained |= part
        else:
            unknown.append(cv2.boundingRect(pts))
    for contour in cv2.findContours(residual, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour) >= 100:
            unknown.append(cv2.boundingRect(contour))
    unknown.extend(b for b in interior.weak_occupancy(gray, mask, threshold, explained) if b not in unknown)
    return points, unknown


@dataclass
class MarkerEvidence:
    mode: str
    quads: list[tuple[int, np.ndarray]]
    predicted: Rim | None = None
    gap_mm: float | None = None
    warning: str = ""


def marker_evidence(camera: rc.TopCalibration, gray: np.ndarray, height: float) -> MarkerEvidence:
    """从同一帧的两个短边标记恢复中心和长边方向。框口尺寸仅为旧图估值。"""
    groups = rc.marker_groups(gray, "aruco")
    quads = [(key, q) for key, found in groups.items() for q in found]
    if not quads:
        return MarkerEvidence("edges", [])
    try:
        pair = rc.unique_pair(groups)
        xy = rc.plane(camera, pair.reshape(-1, 2), height).reshape(2, 4, 2)
        short, long = rc.RIM_PRIOR_MM
        centre, axis = rc.pair_pose(xy, long)
        sizes = np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2)
        if abs(float(np.median(sizes)) - 24) > 4:
            raise ValueError("请核对 24 mm 黑边及安装高度")
        gap = float(np.linalg.norm(xy[1].mean(0) - xy[0].mean(0)))
        if not long + 28 <= gap <= long + 60:
            raise ValueError("请核对两码是否对称贴齐短边")
        across = np.array([axis[1], -axis[0]])
        offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [short / 2, long / 2]
        corners = centre + offsets @ np.array([across, axis])
        pixels = rc.project(camera, corners, height + camera.table_d_m * 1000)
        if (pixels < 2).any() or (pixels >= [638, 478]).any():
            raise ValueError("推算框口超出画面")
        return MarkerEvidence("aruco_estimate", quads, Rim(pixels, corners, height), gap)
    except ValueError as exc:
        return MarkerEvidence("edges", quads, warning=str(exc))


def _locate(
    camera: rc.TopCalibration,
    image: np.ndarray,
    height: float,
    guide: Rim | None = None,
    *,
    use_aruco: bool = False,
) -> tuple:
    if not use_aruco:
        return refine(camera, image, height, guide), MarkerEvidence("edges", [])
    evidence = marker_evidence(camera, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), height)
    proposal = evidence.predicted
    if proposal is None:
        return refine(camera, image, height, guide), evidence
    # 码间轴固定了长短边。拒绝由框底、把手或其他盒子造成的大幅偏移。
    result = refine(camera, image, height, proposal)
    if result is not None:
        fitted = result[0]
        delta = np.linalg.norm(_align(fitted.xy, proposal.xy) - proposal.xy, axis=1)
        if delta.max() <= 6:
            return result, replace(evidence, mode="aruco_edges")
    return (proposal, (False,) * 4, 0.0), evidence


@dataclass
class Reading:
    rim: Rim
    cutoff: tuple
    inside: np.ndarray
    outside: np.ndarray
    unknown: list
    markers: MarkerEvidence
    outside_stable: bool = True
    inside_stable: bool = True
    frame_modes: tuple[str, ...] = ()
    outside_pairs: int = 0
    packed_sizes: tuple[int, ...] = ()
    partial_count: int = 0
    near_rim: tuple = ()


def _points(points):
    return np.asarray(sorted(points, key=lambda p: (p[1], p[0])), dtype=float).reshape(-1, 2)


def _outside_pair(camera: rc.TopCalibration, gray: np.ndarray, contour: np.ndarray) -> list[Cube]:
    """贴靠且有两个独立厚中心才尝试拆分，每半仍须通过 20 mm 单块投影检查。"""
    if not 540 <= cv2.contourArea(contour) <= 2700:
        return []
    x, y, w, h = cv2.boundingRect(contour)
    if min(w, h) < 12 or max(w, h) > 96 or min(x, y) < 3 or x + w >= 637 or y + h >= 477:
        return []
    mask = np.zeros((h + 4, w + 4), np.uint8)
    offset = (x - 2, y - 2)
    cv2.drawContours(mask, [contour], 0, 1, cv2.FILLED, offset=(2 - x, 2 - y))
    mask &= gray[y - 2 : y + h + 2, x - 2 : x + w + 2] < 60
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peaks = (distance == cv2.dilate(distance, np.ones((13, 13), np.uint8))) & (distance > 8)
    n, _, _, centres = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    if n != 3:
        return []
    a, b = centres[1:]
    if np.linalg.norm(b - a) < 12:
        return []
    line = np.rint(np.linspace(a, b, 25)).astype(int)
    radii = distance[line[:, 1], line[:, 0]]
    if radii.min() > 0.8 * min(radii[0], radii[-1]):
        return []
    points = cv2.findNonZero(mask)
    # 接触处的边界不确定。在两个中心之间微调分割线，要求两侧同时符合单块模型。
    axis = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-axis[1], axis[0]])
    delta = points[:, 0] - (a + b) / 2
    for tilt in (0.0, -0.1, 0.1):
        projection = delta @ (axis + tilt * normal)
        for shift in (0, -1, 1, -2, 2):
            first = projection < shift
            cubes = []
            for side in (first, ~first):
                part = np.zeros_like(mask)
                pts = points[side, 0]
                part[pts[:, 1], pts[:, 0]] = 1
                part = cv2.morphologyEx(
                    part, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
                )
                pieces = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset)[0]
                if len(pieces) != 1:
                    break
                cube = fit_contour(camera, pieces[0], gray, 60)
                if cube is None:
                    break
                cubes.append(cube)
            if len(cubes) == 2 and 16 <= np.linalg.norm(cubes[0].top_mm - cubes[1].top_mm) <= 34:
                return cubes
    return []


def _partial_edge(camera: rc.TopCalibration, gray: np.ndarray, rim: Rim, box: tuple) -> int | None:
    """只提示贴着沿的残缺黑块，不用残缺轮廓的中心代替方块中心。"""
    x, y, w, h = box
    region = (gray[y : y + h, x : x + w] < 60).astype(np.uint8)
    contours = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x, y))[0]
    if len(contours) != 1:
        return None
    p = contours[0]
    rect = cv2.minAreaRect(p)
    if cv2.contourArea(p) < 0.72 * np.prod(rect[1]) or cv2.contourArea(p) < 120:
        return None
    xy = rc.plane(camera, cv2.boxPoints(rect), 20)
    sides = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
    if not (7 <= sides.min() <= 26 and 16 <= sides.max() <= 28):
        return None
    for i, (a, b) in enumerate(zip(rim.pixels, np.roll(rim.pixels, -1, axis=0), strict=True)):
        axis = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-axis[1], axis[0]])
        distances = (p[:, 0] - a) @ normal * np.sign((rim.pixels.mean(0) - a) @ normal)
        clipped = -1 <= distances.min() <= 2
        narrow = sides.min() < 17 and sides.min() < 0.77 * sides.max()
        if not clipped and not (narrow and 0 <= distances.min() <= 7):
            continue
        along = (p[distances < distances.min() + 2, 0] - a) @ axis
        if len(along) >= 9 and np.ptp(along) >= 12:
            return i
    return None


def _preview_pair(camera, gray, contour):
    """只读预览。用整组投影补查浅接缝，不将估计点传入规划器。"""
    from .cluster_fit import _refit_pair

    x, y, w, h = cv2.boundingRect(contour)
    if min(x, y) < 3 or x + w >= gray.shape[1] - 2 or y + h >= gray.shape[0] - 2 or max(w, h) > 96:
        return []
    seeds = _cluster(camera, gray, contour)
    if len(seeds) == 2:
        refined = _refit_pair(camera, gray, contour, seeds)
        if refined:
            return [c.top_mm[:2] for c in refined]
        return list(rc.plane(camera, np.array(seeds), 10))
    # 两块平行贴紧时没有明显凹口。只接受中间突变、两侧亮度各自稳定的暗色区域。
    rect = cv2.minAreaRect(contour)
    short, long = sorted(rect[1])
    if short < 12 or not 1.65 * short <= long <= 2.35 * short:
        return []
    sides = np.roll(cv2.boxPoints(rect), -1, axis=0) - cv2.boxPoints(rect)
    axis = sides[np.linalg.norm(sides, axis=1).argmax()] / long
    centre = np.array(rect[0])
    across = np.array([-axis[1], axis[0]])
    pos = (
        centre
        + np.arange(-9, 10)[:, None, None] * axis
        + np.linspace(-0.32, 0.32, 21)[:, None] * short * across
    )
    v = cv2.remap(gray, pos.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    left, right = v[:5].mean(0), v[-5:].mean(0)
    # 横向分区平均可抑制 JPEG 噪声，且分界必须跨过大部分短边。
    delta = (right - left).reshape(7, 3).mean(1)
    if max((delta >= 2).mean(), (delta <= -2).mean()) < 0.8 or abs(delta.mean()) < 4:
        return []
    levels = v.mean(1)
    if max(np.ptp(levels[:5]), np.ptp(levels[-5:])) > 2 or np.max(
        abs(levels[7:14] - levels[4:11])
    ) < 0.7 * abs(delta.mean()):
        return []
    guess = centre + np.array([[-0.25], [0.25]]) * long * axis
    cubes = _refit_pair(camera, gray, contour, guess)
    return [c.top_mm[:2] for c in cubes]


def _paired_tops(camera: rc.TopCalibration, gray: np.ndarray, contour: np.ndarray) -> list[np.ndarray]:
    """用相对凹口提出两个中心，比较两个 20 mm 立方体投影的并集与实际黑区。"""
    x, y, w, h = cv2.boundingRect(contour)
    if (
        min(x, y) < 3
        or x + w >= 637
        or y + h >= 477
        or max(w, h) > 96
        or not 540 <= cv2.contourArea(contour) <= 2700
    ):
        return []
    try:
        defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
    except cv2.error:
        return []
    if defects is None or len(defects) < 2:
        return []
    dips = defects[:, 0]
    i, j = np.argsort(dips[:, 3])[-2:]
    if dips[i, 3] < 2 * 256:
        return []
    a, b = contour[dips[[i, j], 2], 0]
    dx, dy = b - a
    if dx * dx + dy * dy < 16:
        return []
    origin = np.array([x - 10, y - 10])
    mask = np.zeros((h + 20, w + 20), np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, cv2.FILLED, offset=tuple(-origin))
    pixels = cv2.findNonZero(mask)[:, 0] + origin
    mask[10 : h + 10, 10 : w + 10] &= gray[y : y + h, x : x + w] < 60
    if mask.sum() < 0.88 * len(pixels):
        return []
    split = (pixels - a) @ [-dy, dx] < 0
    if not 0.34 < split.mean() < 0.66:
        return []
    centres = np.array([pixels[sel].mean(0) for sel in (split, ~split)])
    xy = rc.plane(camera, centres, 10)
    if not 17 <= np.linalg.norm(xy[0] - xy[1]) <= 31:
        return []
    return list(xy) if _model_match(camera, xy, origin, mask) else []


def _model_match(
    camera: rc.TopCalibration, xy: np.ndarray, origin: np.ndarray, mask: np.ndarray, min_iou: float = 0.80
) -> bool:
    """比较若干独立旋转的 20 mm 立方体与观测轮廓，供只读计数复核。"""
    z = camera.table_d_m * 1000
    angles = np.deg2rad(np.arange(0, 90, 5))
    rot = np.stack((np.cos(angles), np.sin(angles), -np.sin(angles), np.cos(angles)), axis=1).reshape(
        -1, 2, 2
    )
    squares = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]]) @ rot
    vertices = xy[:, None, None, :] + squares
    silhouettes = np.concatenate(
        [rc.project(camera, vertices, z), rc.project(camera, vertices, z + 20)], axis=2
    )
    templates = np.zeros((len(xy), len(angles), *mask.shape), np.uint8)
    for bank, polys in zip(templates, silhouettes, strict=True):
        for template, poly in zip(bank, polys, strict=True):
            cv2.fillConvexPoly(template, cv2.convexHull(np.rint(poly - origin).astype(np.int32)), 1)
    # 独立比较每个方块的可见区域，防止一个大暗区被误拆。
    models = []
    for bank in templates:
        area = bank.sum(axis=(1, 2))
        matched = (bank & mask).sum(axis=(1, 2))
        idx = np.argmax(2 * matched.astype(float) - area)
        if matched[idx] < 0.75 * area[idx]:
            return False
        models.append(bank[idx])
    union = np.maximum.reduce(models)
    iou = (union & mask).sum() / (union | mask).sum()
    overlap = sum(int(p.sum()) for p in models) - int(union.sum())
    return iou >= min_iou and overlap <= 0.18 * union.sum()


def _separate(contour: np.ndarray, rim: Rim) -> bool:
    hull = cv2.convexHull(contour).astype(np.float32)
    return cv2.intersectConvexConvex(rim.pixels.astype(np.float32), hull)[0] <= 0


def _near_rim(
    camera: rc.TopCalibration, gray: np.ndarray, contour: np.ndarray, rim: Rim
) -> np.ndarray | None:
    """仅供预览。黑块整块在框口外、中心在边缘带，且能匹配单块轮廓。"""
    area = cv2.contourArea(contour)
    if not 270 <= area <= 1350 or area < 0.92 * cv2.contourArea(cv2.convexHull(contour)):
        return None
    x, y, w, h = cv2.boundingRect(contour)
    if min(x, y) < 3 or x + w >= 637 or y + h >= 477 or min(w, h) < 12 or max(w, h) > 55:
        return None
    quad = rim.pixels.astype(np.float32)
    if not -40 <= cv2.pointPolygonTest(quad, (x + w / 2, y + h / 2), True) < 0:
        return None
    # 不能将跨沿目标、半个框内方块或有孔零件当作桌面目标。
    if not _separate(contour, rim):
        return None
    origin = np.array([x - 10, y - 10])
    mask = np.zeros((h + 20, w + 20), np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, -1, offset=tuple(-origin))
    count = mask.sum()
    mask[10 : 10 + h, 10 : 10 + w] &= gray[y : y + h, x : x + w] < 60
    if mask.sum() < 0.94 * count:
        return None
    centre = cv2.findNonZero(mask)[:, 0].mean(0) + origin
    xy = rc.plane(camera, centre[None], 10)
    if not -20 <= rim.clearance(xy[0]) <= -5 or not _model_match(camera, xy, origin, mask):
        return None
    return rc.project(camera, xy, camera.table_d_m * 1000 + 20)[0]


def _packed_estimate(camera, gray, contour):
    """只读计数。用整片外轮廓验证一排三块或紧凑四块，禁止生成可执行目标。"""
    from .cluster_fit import _optimize, _quality

    x, y, w, h = cv2.boundingRect(contour)
    if min(x, y) < 3 or x + w >= gray.shape[1] - 2 or y + h >= gray.shape[0] - 2 or max(w, h) > 120:
        return []
    try:
        dips = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
    except cv2.error:
        return []
    if dips is None or np.count_nonzero(dips[:, 0, 3] >= 2.5 * 256) < 2:
        return []
    rect = cv2.minAreaRect(contour)
    poly = cv2.boxPoints(rect)
    edges = np.roll(poly, -1, axis=0) - poly
    short, long = sorted(rect[1])
    axis = edges[np.linalg.norm(edges, axis=1).argmax()] / long
    plane = rc.plane(camera, poly, 10)
    a, b = sorted(np.linalg.norm(plane - np.roll(plane, 1, axis=0), axis=1)[:2])
    if 16 <= a <= 31 and 55 <= b <= 82:
        seeds = rect[0] + np.array([[-1], [0], [1]]) * long / 3 * axis
    elif 36 <= a <= 49 and b <= 51 and long <= 1.22 * short:
        axes = np.array([axis, [-axis[1], axis[0]]])
        seeds = rect[0] + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) @ axes * (long + short) / 8
    else:
        return []
    origin = np.array([x - 12, y - 12])
    mask = np.zeros((h + 24, w + 24), np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, -1, offset=tuple(-origin))
    mask[12 : 12 + h, 12 : 12 + w] &= gray[y : y + h, x : x + w] < 60
    pts = cv2.findNonZero(mask)[:, 0] + origin
    for _ in range(7):
        labels = np.argmin(np.linalg.norm(pts[:, None] - seeds, axis=2), axis=1)
        if np.bincount(labels, minlength=len(seeds)).min() < 0.65 * len(pts) / len(seeds):
            return []
        seeds = np.array([pts[labels == i].mean(0) for i in range(len(seeds))])
    initial = rc.plane(camera, seeds, 10)
    xy, _, models = _optimize(camera, initial, origin, mask)
    iou, quality = _quality(mask, models)
    if iou < 0.90 or len(quality) != len(seeds) or np.linalg.norm(xy - initial, axis=1).max() > 3:
        return []
    if any(rms >= 1.25 or cover < 0.9 or visible < 0.4 for rms, cover, visible in quality):
        return []
    gaps = np.linalg.norm(xy[:, None] - xy, axis=2) + 100 * np.eye(len(xy))
    if gaps.min() < 18.5 or gaps.min(1).max() > 29:
        return []
    return list(xy)


def measure(camera, image, height, guide=None, *, use_aruco: bool = False):
    detection, evidence = _locate(camera, image, height, guide, use_aruco=use_aruco)
    if detection is None:
        return None
    rim, cutoff, _ = detection
    return _read_blocks(camera, image, rim, cutoff, evidence)


def read_locked(camera, image, rim):
    # 只保留框位。当前帧重新提取暗区、遮挡、方块和贴边风险。
    return _read_blocks(camera, image, rim, (False,) * 4, MarkerEvidence("edges", []))


def _read_blocks(camera, image, rim, cutoff, evidence):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 二维码不能计为方块。保留原始帧供显示和保存。
    if evidence.quads:
        image = image.copy()
        for _, quad in evidence.quads:
            cv2.fillConvexPoly(image, np.rint(quad).astype(np.int32), (220, 220, 220))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(rim.pixels).astype(np.int32), 1)
    background = interior.blue_background(image, mask) if rim.blue else None
    inside_gray = gray
    if background is not None:
        inside_gray = gray.copy()
        inside_gray[background] = 255
    inside, unknown = blobs(camera, inside_gray, rim)
    partial = [edge for box in unknown if (edge := _partial_edge(camera, gray, rim, box)) is not None]
    cutoff = tuple(flag or i in partial for i, flag in enumerate(cutoff))
    outside = []
    pairs = 0
    packed = []
    near = []
    for cube in candidates(camera, image):
        if rim.clearance(cube.top_mm) < -20:
            outside.append(cube.pixel)
    # 白桌上的投影阴影会把相邻目标连在一起。第二次分割只补齐通过原始几何检查的单块。
    contours = cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        edge_pixel = _near_rim(camera, gray, contour, rim)
        if edge_pixel is not None:
            if all(np.linalg.norm(edge_pixel - p) > 12 for p in outside):
                near.append(edge_pixel)
                outside.append(edge_pixel)
            continue
        cube = fit_contour(camera, contour, gray, 60)
        if (
            cube is not None
            and rim.clearance(cube.top_mm) < -20
            and all(np.linalg.norm(cube.pixel - p) > 12 for p in outside)
        ):
            outside.append(cube.pixel)
        if cube is None:
            centres = []
            if 1600 <= cv2.contourArea(contour) <= 3600 and _separate(contour, rim):
                centres = _packed_estimate(camera, gray, contour)
            if not centres:
                centres = [c.top_mm[:2] for c in _outside_pair(camera, gray, contour)]
            # 先做整组拟合，避免相邻帧在凹口分割和联合拟合的两个中心之间跳变。
            if not centres and 850 <= cv2.contourArea(contour) <= 2700 and _separate(contour, rim):
                centres = _preview_pair(camera, gray, contour)
            if not centres:
                centres = _paired_tops(camera, gray, contour)
            if not centres:
                continue
            gaps = [rim.clearance(p) for p in centres]
            if max(gaps) > -5:
                continue
            if max(gaps) >= -20 and not _separate(contour, rim):
                continue
            pixels = rc.project(camera, np.array(centres), camera.table_d_m * 1000 + 20)
            if all(all(np.linalg.norm(c - p) > 12 for p in outside) for c in pixels):
                near.extend(p for p, gap in zip(pixels, gaps, strict=True) if gap >= -20)
                outside.extend(pixels)
                if len(centres) == 2:
                    pairs += 1
                else:
                    packed.append(len(centres))
    return Reading(
        rim,
        cutoff,
        _points(inside),
        _points(outside),
        unknown,
        evidence,
        outside_pairs=pairs,
        packed_sizes=tuple(sorted(packed)),
        partial_count=len(partial),
        near_rim=tuple(near),
    )


def _match(a, b):
    if len(a) != len(b):
        return False
    close = np.linalg.norm(a[:, None] - b, axis=2) <= 5
    return bool(np.all(close.sum(0) == 1) and np.all(close.sum(1) == 1))


def consistent(a, b):
    return _same_rim(a, b) and _match(a.inside, b.inside) and bool(a.unknown) == bool(b.unknown)


def burst(camera, frames, height, *, use_aruco: bool = False, locked=None):
    """逐帧检查占用。已验证的静态框无需重复全图搜索。"""
    if not frames:
        raise ValueError("没有可复核的原图")
    thumbs = [_thumbnail(frame) for frame in frames]
    if len(thumbs) >= 3 and sum(_moving(a, b) for a, b in zip(thumbs, thumbs[1:], strict=False)) >= 2:
        raise ValueError("连续帧画面变化过大，暂不判断框内外。")
    if locked is not None and not use_aruco:
        rows = [read_locked(camera, f, r) for f, r in zip(frames, locked.samples, strict=True)]
    else:
        seed = next(
            (
                hit[0]
                for f in frames
                if (hit := _locate(camera, f, height, use_aruco=use_aruco)[0]) is not None
            ),
            None,
        )
        if seed is None:
            raise ValueError("六帧未找到完整投放框，请检查画面。")
        rows = [measure(camera, f, height, seed, use_aruco=use_aruco) for f in frames]
    hits = [r for r in rows if r is not None]
    if len(hits) != len(frames):
        raise ValueError(f"仅 {len(hits)}/{len(frames)} 帧找到投放框，结果待复核。")
    if not all(consistent(a, b) for i, a in enumerate(hits) for b in hits[:i]):
        raise ValueError("框口或方块跨帧不一致，请等画面稳定后重试。")
    last = hits[-1]
    corners = np.array([_align(r.rim.pixels, last.rim.pixels) for r in hits])
    median = np.median(corners, axis=0)
    spread = np.linalg.norm(corners[:, None] - corners, axis=3).max()
    # _align 可能改变起点及环绕方向，按边中点配对遮挡标志。
    flags_by_edge = []
    for row, aligned in zip(hits, corners, strict=True):
        mid = (row.rim.pixels + np.roll(row.rim.pixels, -1, axis=0)) / 2
        ref = (aligned + np.roll(aligned, -1, axis=0)) / 2
        indices = np.argmin(np.linalg.norm(ref[:, None] - mid, axis=2), axis=1)
        flags_by_edge.append([row.cutoff[i] for i in indices])
    flags = tuple(bool(flag) for flag in np.any(flags_by_edge, axis=0))
    outside_stable = all(
        _match(a.outside, b.outside) and a.packed_sizes == b.packed_sizes
        for i, a in enumerate(hits)
        for b in hits[:i]
    )
    return replace(
        last,
        rim=replace(last.rim, pixels=median),
        cutoff=flags,
        partial_count=min(r.partial_count for r in hits),
        outside_stable=outside_stable,
        frame_modes=tuple(r.markers.mode for r in hits),
    ), float(spread)


def _thumbnail(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)


def _moving(a: np.ndarray, b: np.ndarray) -> bool:
    """排除显著运动，静态图像的残缺目标仍要走几何检查。"""
    return np.count_nonzero(cv2.absdiff(a, b) > 18) > 0.006 * a.size


def _same_rim(a, b):
    return np.max(np.linalg.norm(_align(a.rim.pixels, b.rim.pixels) - b.rim.pixels, axis=1)) <= 6


def _smooth_confirmed(old, current):
    """只平滑本帧已一一匹配的位置，按上次顺序编号，绝不补上丢失目标。"""
    if not len(old):
        return current
    indices = np.linalg.norm(old[:, None] - current, axis=2).argmin(axis=1)
    return 0.5 * old + 0.5 * current[indices]


LOCK_MM = 5.0


class RimLock:
    """只读视图的固定框位。逐帧沿四条边的法线量位移，永远对照初始帧。"""

    def __init__(self, camera, frame, rim, *, reference: np.ndarray | None = None):
        self.rim = rim
        self.camera = camera
        edge = np.roll(rim.xy, -1, axis=0) - rim.xy
        unit = edge / np.linalg.norm(edge, axis=1)[:, None]
        normal = np.column_stack((-unit[:, 1], unit[:, 0]))
        centers = rim.xy[:, None] + np.linspace(0.12, 0.88, 24)[:, None] * edge[:, None]
        offsets = np.arange(-15, 16)
        # 向框外多取 4 mm，减少新投放黑块对内沿的干扰。
        outward = np.sign(normal[0] @ (centers[0].mean(0) - rim.xy.mean(0)))
        grid = centers[:, :, None] + normal[:, None, None] * (offsets[:, None] + outward * 4)
        self.grid = (
            rc.project(camera, grid, rim.height_mm + camera.table_d_m * 1000)
            .reshape(-1, 31, 2)
            .astype(np.float32)
        )
        self.reference = self._profiles(frame)[:, :, 9:22] if reference is None else reference
        # 刚体小位移在各条法线上的投影，同时估计平移和绕中心的转角。
        radius = centers - rim.xy.mean(0)
        lever = radius[:, :, 0] * normal[:, None, 1] - radius[:, :, 1] * normal[:, None, 0]
        self.design = np.dstack((np.broadcast_to(normal[:, None], centers.shape), lever))

    def _profiles(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.remap(gray, self.grid, None, cv2.INTER_LINEAR).reshape(4, 24, 31).astype(np.float32)

    def estimate(self, frame):
        """返回相对初始四角的位移向量，单位 mm。单边丢失、被遮挡或位移不符合刚体时返回 None。"""
        strips = self._profiles(frame)
        samples = np.lib.stride_tricks.sliding_window_view(strips, 13, axis=2)
        ref = self.reference
        # 不把黑块边缘、黑色画外区域当作白框。亮度去均值以抵消轻微曝光变化。
        valid = (samples.min(-1) > 70) & (ref.min(-1)[:, :, None] > 70)
        a = ref - ref.mean(-1, keepdims=True)
        b = samples - samples.mean(-1, keepdims=True)
        scale = np.sqrt((a * a).sum(-1)[:, :, None] * (b * b).sum(-1))
        corr = (a[:, :, None] * b).sum(-1) / np.maximum(scale, 1)
        corr[~valid] = -1
        offset = corr.argmax(-1).astype(float) - 9
        keep = (corr.max(-1) >= 0.78) & (np.ptp(ref, axis=-1) >= 7)
        for step in range(3):
            if keep.sum(1).min() < 6 or keep.sum() < 42:
                return None
            params, _, rank, _ = np.linalg.lstsq(self.design[keep], offset[keep], rcond=None)
            if rank != 3:
                return None
            error = np.abs(self.design @ params - offset)
            keep &= error <= max(2.5 if step == 0 else 1.25, 2.5 * np.median(error[keep]))
        if keep.sum(1).min() < 6 or keep.sum() < 42 or np.percentile(error[keep], 90) > 1.6:
            return None
        corners = self.rim.xy - self.rim.xy.mean(0)
        delta = params[:2] + params[2] * np.column_stack((-corners[:, 1], corners[:, 0]))
        return delta

    def track(self, camera, frame, height):
        if camera is not self.camera or height != self.rim.height_mm:
            return None
        if self.rim.blue:
            # 深蓝边缘低于白框模板的亮度下限。每帧重新拟合并对比初始四角。
            _, measured = blue_rim(camera, frame, height, self.rim.pixels)
            if measured is None:
                return None
            d = float(np.linalg.norm(measured.xy - self.rim.xy, axis=1).max())
            return (d, measured) if d <= LOCK_MM else None
        delta = self.estimate(frame)
        d = None if delta is None else float(np.linalg.norm(delta, axis=1).max())
        if d is None or d > LOCK_MM:
            return None
        xy = self.rim.xy + delta
        px = rc.project(camera, xy, camera.table_d_m * 1000 + height)
        return d, Rim(px, xy, height)


@dataclass
class LockedBurst:
    lock: RimLock
    shifts: list[float]
    samples: list[Rim]
    reused: bool


def confirm_lock(camera, frames, height, previous=None):
    """仅用于只读复核。建锁须两帧都有四边，沿用时逐帧验证原始模板，绝不递推。"""
    if len(frames) < 2:
        return None
    lock = previous
    if lock is None:
        seed = refine(camera, frames[0], height)
        if seed is None:
            return None
        first = refine(camera, frames[0], height, seed[0])
        second = refine(camera, frames[1], height, seed[0])
        if first is None or second is None:
            return None
        if not first[0].blue and min(first[2], second[2]) < 40:
            return None
        try:
            first[0].check(second[0], LOCK_MM)
        except ValueError:
            return None
        lock = RimLock(camera, frames[0], first[0])
    shifts = []
    samples = []
    for frame in frames:
        tracked = lock.track(camera, frame, height)
        if tracked is None:
            return None
        shifts.append(tracked[0])
        samples.append(tracked[1])
    return LockedBurst(lock, shifts, samples, previous is not None)


class Tracker:
    """只供预览。新位置连续出现两帧才切换，短时丢失只画过期框，不输出旧计数。"""

    def __init__(self, *, use_aruco: bool = False, enable_lock=True):
        self.enable_lock = enable_lock and not use_aruco
        self.use_aruco = use_aruco
        self.previous_frame = None
        self.anchor = None
        self.moving = False
        self.last = self.pending = None
        self.when = self.pending_since = -np.inf

        self.lock = None
        self.shift_mm = None
        self.fit_calls = 0

    def reset(self):
        self.lock = self.last = self.pending = self.anchor = None
        self.shift_mm = None

    def update(self, camera, frame, height):
        now = monotonic()
        current = _thumbnail(frame)
        self.moving = self.previous_frame is not None and _moving(self.previous_frame, current)
        self.previous_frame = current
        if self.lock is not None:
            tracked = self.lock.track(camera, frame, height)
            if tracked is None:
                self.reset()
            elif self.moving:
                self.shift_mm = tracked[0]
                # 画面其他位置有运动，保留已核实的框位，不沿用任何计数。
                self.last = self.pending = None
                return None, False
            else:
                self.shift_mm, measured = tracked
                fresh = read_locked(camera, frame, measured)
                # 用轻量位移修正当前帧的分类掩膜，显示位置锁在初始框，防止边线闪跳。
                return self.accept(replace(fresh, rim=self.lock.rim), now)
        if self.moving:
            self.reset()
            return None, False
        if now - self.when > 0.45:
            self.last = None
        prior = self.last or (self.pending if now - self.pending_since <= 0.45 else None)
        guide = self.anchor if prior else None
        fresh = measure(camera, frame, height, guide, use_aruco=self.use_aruco)
        self.fit_calls += 1
        if fresh is None and guide is not None:
            fresh = measure(camera, frame, height, use_aruco=self.use_aruco)
            self.fit_calls += 1
            guide = None
        if fresh is None:
            self.anchor = None
        elif guide is None or not _same_rim(fresh, prior):
            self.anchor = fresh.rim
        if self.enable_lock and fresh is not None and prior is not None and guide is not None:
            try:
                prior.rim.check(fresh.rim, LOCK_MM)
            except ValueError:
                self.last = self.pending = None
            else:
                candidate = RimLock(camera, frame, fresh.rim)
                if candidate.track(camera, frame, height) is not None:
                    self.shift_mm = 0.0
                    self.lock = candidate
        return self.accept(fresh, now)

    def accept(self, fresh, now):
        if now - self.when > 0.45:
            self.last = None
        if now - self.pending_since > 0.45:
            self.pending = None
        if fresh is not None and self.last is not None and _same_rim(self.last, fresh):
            previous = self.last
            old = _align(self.last.rim.pixels, fresh.rim.pixels)
            fresh = replace(
                fresh,
                rim=replace(fresh.rim, pixels=0.75 * old + 0.25 * fresh.rim.pixels),
            )
        elif fresh is None or self.pending is None or not _same_rim(self.pending, fresh):
            self.pending, self.pending_since = fresh, now
            return self.last, False
        else:
            previous = self.pending
        # 框内和框外分别确认。未确认的一侧不显示点位，也不清除另一侧或框沿。
        inside_ok = (
            _match(previous.inside, fresh.inside)
            and bool(previous.unknown) == bool(fresh.unknown)
            and previous.partial_count == fresh.partial_count
        )
        outside_ok = _match(previous.outside, fresh.outside) and previous.packed_sizes == fresh.packed_sizes
        self.last, self.when, self.pending = fresh, now, None
        inside = _smooth_confirmed(previous.inside, fresh.inside) if inside_ok else _points([])
        outside, near = fresh.outside, fresh.near_rim
        if outside_ok and len(outside):
            outside = _smooth_confirmed(previous.outside, fresh.outside)
            # 紫圈跟随本帧的近框判断，不平滑净空或风险标志。
            near = tuple(outside[np.linalg.norm(outside - p, axis=1).argmin()] for p in fresh.near_rim)
        return replace(
            fresh,
            inside=inside,
            inside_stable=inside_ok,
            outside=outside,
            near_rim=near,
            outside_stable=outside_ok,
        ), True


def overlay(image, row, valid):
    view = image.copy()
    if row is None:
        return view
    poly = np.rint(row.rim.pixels).astype(np.int32)
    for i, (a, b) in enumerate(zip(poly, np.roll(poly, -1, axis=0), strict=True)):
        if valid and row.markers.mode != "aruco_estimate":
            cv2.line(
                view,
                a,
                b,
                (0, 210, 255) if row.cutoff[i] else (251, 207, 12),
                2,
                cv2.LINE_AA,
            )
        else:
            for t in np.arange(0, 1, 0.1):
                cv2.line(
                    view,
                    np.int32(a + t * (b - a)),
                    np.int32(a + (t + 0.05) * (b - a)),
                    (0, 185, 255) if valid else (150, 160, 170),
                    1,
                )
    if valid:
        for key, q in row.markers.quads:
            poly = np.rint(q).astype(np.int32)
            color = (220, 100, 244) if row.markers.predicted else (0, 180, 255)
            cv2.polylines(view, [poly], True, color, 2, cv2.LINE_AA)
            x, y = poly.min(axis=0)
            cv2.putText(
                view,
                str(key),
                (int(x), max(14, int(y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
        for i, p in enumerate(np.rint(row.inside).astype(np.int32), 1):
            cv2.circle(view, p, 9, (0, 185, 255), 1, cv2.LINE_AA)
            cv2.putText(
                view,
                str(i),
                tuple(p + [-4, 5]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 226, 255),
                1,
                cv2.LINE_AA,
            )
        for p in np.rint(row.outside).astype(np.int32) if row.outside_stable else ():
            close = any(np.linalg.norm(p - q) < 2 for q in row.near_rim)
            cv2.circle(
                view,
                p,
                11 if row.outside_pairs or row.packed_sizes or close else 20,
                (233, 90, 235) if close else ((0, 185, 255) if row.packed_sizes else (115, 248, 96)),
                2,
                cv2.LINE_AA,
            )
        for x, y, w, h in row.unknown:
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 95, 235), 2)
    return view
