"""只读框口复核。整图找黑块被框沿截断的位置，不向运动控制提供外参或计数。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import monotonic

import cv2
import numpy as np

from ..hover_vision import Cube, candidates, fit_contour
from . import rim_check as rc
from .scene import Rim, _align

GRID = np.indices((161, 161))[::-1].transpose(1, 2, 0) - 80


def _edges(strip, span, extent, chroma=None):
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
    penalty = 0.95 * gap + 0.11 * abs(left[:, None] + right)
    scores = a[:, None] + b - penalty
    scores[(gap > 7) | (a[:, None] < 2.0) | (b < 2.0)] = -np.inf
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


def refine(camera, image, height, guide=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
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
            result = _search(camera, gray, height, centre, axis, tracking=False, tint=tint, image=image)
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
    return _search(camera, gray, height, centre, axis, tracking=True, tint=tint)


def _search(camera, gray, height, centre, axis, tracking, tint=None, image=None):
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
    short, long = rc.RIM_PRIOR_MM
    for angle in angles:
        m = cv2.getRotationMatrix2D((80, 80), angle, 1)
        rotated = cv2.warpAffine(patch, m, (161, 161), borderMode=cv2.BORDER_REPLICATE)
        rotated_tint = cv2.warpAffine(chroma, m, (161, 161), borderMode=cv2.BORDER_REPLICATE)
        for swap in [False] if tracking else [False, True]:
            v = rotated.T if swap else rotated
            t = rotated_tint.T if swap else rotated_tint
            a, b = _edges(v.T, short, long, t.T), _edges(v, long, short, t)
            score = a[0] + b[0] - abs(angle) * 0.12
            if score <= (winners[swap][2] if swap in winners else 30) or min(a[0], b[0]) < 11:
                continue
            rect = np.array([[a[1], b[1]], [a[2], b[1]], [a[2], b[2]], [a[1], b[2]]])
            if swap:
                rect = rect[:, ::-1]
            xy = rect @ m[:, :2] @ basis + centre
            px = rc.project(camera, xy, height + camera.table_d_m * 1000)
            if (px < 2).any() or (px >= [638, 478]).any():
                continue
            winners[swap] = Rim(px, xy, height), (b[3][0], a[3][1], b[3][1], a[3][0]), score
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
    # 保留原始外轮廓，在腐蚀容易切断细连接时先做整组复核。
    for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        centres = _cluster(camera, gray, contour)
        if centres:
            points.extend(centres)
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
        else:
            unknown.append(cv2.boundingRect(pts))
    for contour in cv2.findContours(residual, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour) >= 100:
            unknown.append(cv2.boundingRect(contour))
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
    frame_modes: tuple[str, ...] = ()
    outside_pairs: int = 0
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
    if not (7 <= sides.min() < 17 and 16 <= sides.max() <= 26 and sides.min() < 0.77 * sides.max()):
        return None
    for i, (a, b) in enumerate(zip(rim.pixels, np.roll(rim.pixels, -1, axis=0), strict=True)):
        axis = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-axis[1], axis[0]])
        distances = (p[:, 0] - a) @ normal * np.sign((rim.pixels.mean(0) - a) @ normal)
        if not 0 <= distances.min() <= 7:
            continue
        along = (p[distances < distances.min() + 2, 0] - a) @ axis
        if len(along) >= 9 and np.ptp(along) >= 12:
            return i
    return None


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


def measure(camera, image, height, guide=None, *, use_aruco: bool = False):
    detection, evidence = _locate(camera, image, height, guide, use_aruco=use_aruco)
    if detection is None:
        return None
    rim, cutoff, _ = detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 二维码不能计为方块。保留原始帧供显示和保存。
    if evidence.quads:
        image = image.copy()
        for _, quad in evidence.quads:
            cv2.fillConvexPoly(image, np.rint(quad).astype(np.int32), (220, 220, 220))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inside, unknown = blobs(camera, gray, rim)
    partial = [edge for box in unknown if (edge := _partial_edge(camera, gray, rim, box)) is not None]
    cutoff = tuple(flag or i in partial for i, flag in enumerate(cutoff))
    outside = []
    pairs = 0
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
            pair = _outside_pair(camera, gray, contour)
            centres = [c.top_mm[:2] for c in pair] or _paired_tops(camera, gray, contour)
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
                pairs += 1
    return Reading(
        rim,
        cutoff,
        _points(inside),
        _points(outside),
        unknown,
        evidence,
        outside_pairs=pairs,
        partial_count=len(partial),
        near_rim=tuple(near),
    )


def _match(a, b):
    if len(a) != len(b):
        return False
    close = np.linalg.norm(a[:, None] - b, axis=2) <= 5
    return bool(np.all(close.sum(0) == 1) and np.all(close.sum(1) == 1))


def consistent(a, b):
    return (
        np.max(np.linalg.norm(_align(a.rim.pixels, b.rim.pixels) - b.rim.pixels, axis=1)) <= 6
        and _match(a.inside, b.inside)
        and bool(a.unknown) == bool(b.unknown)
    )


def burst(camera, frames, height, *, use_aruco: bool = False):
    """每次从新原图初始化。共用搜索起点，每帧仍须找到四边和对应的方块。"""
    if not frames:
        raise ValueError("没有可复核的原图")
    thumbs = [_thumbnail(frame) for frame in frames]
    if len(thumbs) >= 3 and sum(_moving(a, b) for a, b in zip(thumbs, thumbs[1:], strict=False)) >= 2:
        raise ValueError("连续帧画面变化过大，暂不判断框内外。")
    seed = next(
        (hit[0] for f in frames if (hit := _locate(camera, f, height, use_aruco=use_aruco)[0]) is not None),
        None,
    )
    if seed is None:
        raise ValueError("六帧未找到完整白框，请检查画面。")
    rows = [measure(camera, f, height, seed, use_aruco=use_aruco) for f in frames]
    hits = [r for r in rows if r is not None]
    if len(hits) != len(frames):
        raise ValueError(f"仅 {len(hits)}/{len(frames)} 帧找到白框，结果待复核。")
    if not all(consistent(a, b) for i, a in enumerate(hits) for b in hits[:i]):
        raise ValueError("框口或方块跨帧不一致，请等画面稳定后重试。")
    last = hits[-1]
    corners = np.array([_align(r.rim.pixels, last.rim.pixels) for r in hits])
    median = np.median(corners, axis=0)
    spread = np.linalg.norm(corners[:, None] - corners, axis=3).max()
    flags = tuple(sum(row.cutoff[i] for row in hits) > len(hits) / 2 for i in range(4))
    outside_stable = all(_match(a.outside, b.outside) for i, a in enumerate(hits) for b in hits[:i])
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


class Tracker:
    """只供预览。新位置连续出现两帧才切换，短时丢失只画过期框，不输出旧计数。"""

    def __init__(self, *, use_aruco: bool = False):
        self.use_aruco = use_aruco
        self.previous_frame = None
        self.anchor = None
        self.moving = False
        self.last = self.pending = None
        self.when = self.pending_since = -np.inf

    def update(self, camera, frame, height):
        now = monotonic()
        current = _thumbnail(frame)
        self.moving = self.previous_frame is not None and _moving(self.previous_frame, current)
        self.previous_frame = current
        if self.moving:
            self.last = self.pending = self.anchor = None
            return None, False
        if now - self.when > 0.45:
            self.last = None
        prior = self.last or (self.pending if now - self.pending_since <= 0.45 else None)
        # 静止时和六帧复核使用相同的搜索起点。每帧重找四边，不递推上帧的像素取整误差。
        guide = self.anchor if prior else None
        fresh = measure(camera, frame, height, guide, use_aruco=self.use_aruco)
        if fresh is None and guide is not None:
            fresh = measure(camera, frame, height, use_aruco=self.use_aruco)
            guide = None
        if fresh is None:
            self.anchor = None
        elif (
            guide is None
            or np.linalg.norm(_align(fresh.rim.pixels, guide.pixels) - guide.pixels, axis=1).max() > 6
        ):
            self.anchor = fresh.rim
        return self.accept(fresh, now)

    def accept(self, fresh, now):
        if now - self.when > 0.45:
            self.last = None
        if now - self.pending_since > 0.45:
            self.pending = None
        if fresh is not None and self.last is not None and consistent(self.last, fresh):
            previous = self.last
            old = _align(self.last.rim.pixels, fresh.rim.pixels)
            fresh = replace(
                fresh,
                rim=replace(fresh.rim, pixels=0.75 * old + 0.25 * fresh.rim.pixels),
            )
        elif fresh is None or self.pending is None or not consistent(self.pending, fresh):
            self.pending, self.pending_since = fresh, now
            return self.last, False
        else:
            previous = self.pending
        # 框外一次漏检只让框外计数进入待复核，保留本帧已识别的框口和内部标记。
        fresh = replace(fresh, outside_stable=_match(previous.outside, fresh.outside))
        self.last, self.when, self.pending = fresh, now, None
        return fresh, True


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
                11 if row.outside_pairs or close else 20,
                (233, 90, 235) if close else (115, 248, 96),
                2,
                cv2.LINE_AA,
            )
        for x, y, w, h in row.unknown:
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 95, 235), 2)
    return view
