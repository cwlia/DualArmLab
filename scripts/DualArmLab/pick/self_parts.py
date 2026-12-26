"""640×480 主摄中联合识别夹爪孔板、窄臂件和腕摄电路板，仅用于区分占用来源。"""

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def _board_texture(patch: np.ndarray) -> bool:
    # 腕摄背面有多个独立亮焊点。实心方块、带单个反光点的方块都不匹配。
    h, w = patch.shape
    stats = cv2.connectedComponentsWithStats((patch > 90).astype(np.uint8))[2]
    return sum(
        0 < x and 0 < y and x + a < w and y + b < h and 2 <= size <= 32
        for x, y, a, b, size in stats[1:]
    ) >= 8


def _plates(gray: np.ndarray, scale: float):
    # 孔板上有两排错列小孔，沿腕摄方向分为两组。仅有散乱黑点不作为证据。
    _, _, stats, centers = cv2.connectedComponentsWithStats((gray < 90).astype(np.uint8))
    holes = centers[(stats[:, 4] >= 12) & (stats[:, 4] <= 50) & (stats[:, 2:4].max(1) <= 9)]
    if not 7 <= len(holes) <= 100:
        return
    seen = set()
    for seed in holes:
        ids = tuple(np.flatnonzero(np.linalg.norm(holes - seed, axis=1) < 0.65 * scale))
        if len(ids) != 7 or ids in seen:
            continue
        seen.add(ids)
        yield holes[list(ids)]


def _assembly(holes, board, arm, axis, scale):
    center = holes.mean(0)
    approach = board - center
    length = np.linalg.norm(approach)
    if not 4.2 * scale < length < 5.8 * scale:
        return False
    forward = approach / length
    left = np.array([-forward[1], forward[0]])
    # 臂件必须位于孔板与腕摄之间的同一侧，并与该组件同向延伸。
    relative = (arm - center) / length
    if not (0.46 < relative @ forward < 0.68 and 0.28 < relative @ left < 0.48):
        return False
    if abs(axis @ forward) < 0.83:
        return False
    offsets = (holes - center) / scale
    depth = offsets @ forward
    rows = [depth < 0, depth >= 0]
    if rows[0].sum() != 3 or not 0.30 < depth[rows[1]].mean() - depth[rows[0]].mean() < 0.56:
        return False
    for select in rows:
        spacing = np.diff(np.sort(offsets[select] @ left))
        if np.ptp(depth[select]) > 0.17 or not np.all((spacing > 0.19) & (spacing < 0.41)):
            return False
    return True


def self_boxes(image: np.ndarray, boxes: set[Box]) -> set[Box]:
    """仅返回同帧唯一匹配的两个原始连通框。其余区域及规划避障边界必须保留。"""
    if image.shape != (480, 640, 3) or image.dtype != np.uint8 or len(boxes) < 2:
        return set()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, labels, stats, centers = cv2.connectedComponentsWithStats((gray < 60).astype(np.uint8))
    boards, arms = [], []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        box = (int(x), int(y), int(w), int(h))
        if box not in boxes or not (12 <= min(w, h) and max(w, h) <= 74 and 300 <= area <= 2200):
            continue
        mask = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        points = cv2.findNonZero(mask)
        rect = cv2.minAreaRect(points)
        short, long = sorted(rect[1])
        if not (short > 0 and long > 0):
            continue
        fill = area / (short * long)
        radius = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5).max()
        if 35 <= short <= long <= 55 and short / long > 0.88 and 0.53 < fill < 0.78:
            if radius < 0.20 * short and _board_texture(gray[y : y + h, x : x + w]):
                boards.append((box, centers[i], long))
        elif 10 <= short <= 16 and 3.2 < long / short < 5 and 0.74 < fill < 0.98 and radius < 8:
            axis = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
            arms.append((box, centers[i], axis, long))
    if len(boards) != 1 or not arms:
        return set()
    board_box, board, scale = boards[0]
    matches = [
        arm_box
        for holes in _plates(gray, scale)
        for arm_box, arm, axis, length in arms
        if 0.95 < length / scale < 1.35 and _assembly(holes, board, arm, axis, scale)
    ]
    return {board_box, matches[0]} if len(matches) == 1 else set()
