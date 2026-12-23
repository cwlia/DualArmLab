"""主摄场景。每次重新检测，跨帧用空间邻近关联，禁止靠轮廓返回顺序跟踪。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..calibration import live_xyz, positions
from ..calibration.preview_text import _cjk_font, _lines
from ..hover_vision import FRAMES, SIDE_MM, Cube, candidates
from . import interior

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..vision_calibration import TopCalibration
    from .plan import Until


def distance(a: Cube, b: Cube) -> float:
    """同一底座系下的水平距离，单位 mm。"""
    return float(np.linalg.norm(a.top_mm[:2] - b.top_mm[:2]))


def match(old: Sequence[Cube], new: Sequence[Cube], tolerance: float = 2) -> list[Cube]:
    """一一匹配，缺失、新增、重叠或多解均不继续。"""
    if len(old) != len(new):
        raise ValueError(f"方块数从 {len(old)} 变为 {len(new)}，请重拍")
    aligned = []
    seen = set()
    for cube in old:
        indices = [i for i, other in enumerate(new) if distance(cube, other) <= tolerance]
        if len(indices) != 1 or indices[0] in seen:
            raise ValueError(f"方块位移超过 {tolerance:g} mm 或目标关联不唯一")
        seen.add(indices[0])
        aligned.append(new[indices[0]])
    return aligned


def _align(quad: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """允许直线检测器给出不同的起点和环绕方向。"""
    return min(
        (np.roll(points, i, axis=0) for points in (quad, quad[::-1]) for i in range(4)),
        key=lambda points: np.linalg.norm(points - reference),
    )


@dataclass(frozen=True)
class Rim:
    """框口四角在原图和距桌面 height_mm 的水平面内的投影。"""

    pixels: np.ndarray
    xy: np.ndarray
    height_mm: float

    def clearance(self, xy: np.ndarray) -> float:
        """正值在框内，负值在框外。保守留出圆角和边沿。"""
        return cv2.pointPolygonTest(np.float32(self.xy), tuple(map(float, xy[:2])), True)

    def check(self, other: Rim, tolerance: float = 5) -> None:
        """投放需要稳定的框位。检测差异本身不能证明实物移动。"""
        deviation = np.linalg.norm(self.xy - _align(other.xy, self.xy), axis=1)
        if self.height_mm != other.height_mm:
            raise ValueError("两次框沿高度配置不一致")
        if deviation.max() > tolerance:
            raise ValueError(
                f"投放框定位不一致，角点最大差 {deviation.max():.2f} mm，允许 {tolerance:g} mm。请复核框沿识别"
            )

    def slots(self, occupied: Sequence[Cube], multiple: bool) -> list[np.ndarray]:
        """单块优先中心，多块分散投放。每次根据实拍重算并避开已放物。"""
        centre = self.xy.mean(axis=0)
        offsets = []
        for i in (1, 3):
            edge = self.xy[i] - self.xy[0]
            length = np.linalg.norm(edge)
            offsets.append(edge / length * min(22, max(0, length / 2 - 21)))
        u, v = offsets
        points = [centre + a * u + b * v for a in (-1, 1) for b in (-1, 1)]
        if not multiple and not occupied:
            points.insert(0, centre)
        return [
            p
            for p in points
            if self.clearance(p) >= 20 and all(np.linalg.norm(p - c.top_mm[:2]) >= 31 for c in occupied)
        ]


@dataclass(frozen=True)
class Scene:
    """桌上可见方块、框内方块与本轮框口。空场不等同于任务成功。"""

    outside: tuple[Cube, ...]
    inside: tuple[Cube, ...]
    rim: Rim | None
    extra_rims: tuple[Rim, ...] = ()
    unresolved: tuple[interior.Unresolved, ...] = ()

    @property
    def inside_label(self) -> str:
        if not self.unresolved:
            return f"框内 {len(self.inside)} 块"
        if all(region.pair_px for region in self.unresolved):
            estimate = len(self.inside) + 2 * len(self.unresolved)
            return f"框内约 {estimate} 块（确认 {len(self.inside)}，有粘连）"
        return f"框内确认 {len(self.inside)} 块，另有不明占用"

    def require_resolved(self) -> None:
        if self.unresolved:
            raise ValueError(f"{self.inside_label}，暂停投放与计数，请分开贴靠方块或移除遮挡")

    @property
    def rims(self) -> tuple[Rim, ...]:
        """不投放时保留各帧识别的轮廓，避免平均后漏掉靠近路径的框沿。"""
        return (self.rim, *self.extra_rims) if self.rim is not None else ()

    def rim_clearance(self, xy: np.ndarray) -> float:
        """与 Rim.clearance 同号，按所有已见轮廓中最靠近点的边界检查框外净空。"""
        return max((rim.clearance(xy) for rim in self.rims), default=-math.inf)

    @classmethod
    def classify(cls, cubes: Sequence[Cube], rims: Sequence[Rim]) -> Scene:
        inside, outside = [], []
        for cube in cubes:
            d = max((rim.clearance(cube.top_mm) for rim in rims), default=-math.inf)
            if d >= SIDE_MM / 2:
                inside.append(cube)
            elif d < -SIDE_MM:
                outside.append(cube)
            else:
                raise ValueError("方块与框边过近，无法确认在框内还是框外")
        return cls(tuple(outside), tuple(inside), rims[0] if rims else None, tuple(rims[1:]))

    def share_obstacle(self, fresh: Scene) -> tuple[Scene, Scene]:
        """悬停和抓取只需避开白框。用两次所见的全部轮廓重新划分框内外，保留原方块对象。"""
        rims = self.rims + fresh.rims
        return (
            Scene.classify(self.outside + self.inside, rims),
            Scene.classify(fresh.outside + fresh.inside, rims),
        )

    def number(self, cube: Cube) -> int:
        """序号仅对应本次成像，重拍后按物理位置重新关联。"""
        return next(i for i, c in enumerate(self.outside, 1) if c is cube)

    def check_rim(self, fresh: Scene) -> None:
        """投放前对比独立定位的框口。仅避障时两组方块已按同一组框沿分类。"""
        if self.rim is fresh.rim:
            return
        if (self.rim is None) != (fresh.rim is None):
            raise ValueError("白框可见性发生变化")
        if self.rim is not None and fresh.rim is not None:
            self.rim.check(fresh.rim)

    def check(self, fresh: Scene) -> list[Cube]:
        """返回按原顺序排列的复拍目标，禁止重新选块。"""
        self.require_resolved()
        fresh.require_resolved()
        self.check_rim(fresh)
        match(self.inside, fresh.inside)
        return match(self.outside, fresh.outside)

    def after_place(self, fresh: Scene, target: Cube) -> Cube:
        """只有旧块仍在、锁定目标消失且框内多出一块，才记为完成。"""
        self.require_resolved()
        fresh.require_resolved()
        if self.rim is None or fresh.rim is None:
            raise ValueError("撤离后没有看到完整白框，放置待核对")
        self.rim.check(fresh.rim)
        match([c for c in self.outside if c is not target], fresh.outside, 4)
        new = [c for c in fresh.inside if all(distance(c, old) > 5 for old in self.inside)]
        if len(new) != 1:
            raise ValueError("框内没有唯一新增方块，放置待核对")
        match(self.inside, [c for c in fresh.inside if c is not new[0]], 5)
        return new[0]


def detect_rim(
    camera: TopCalibration, image: np.ndarray, height_mm: float, guide: np.ndarray | None = None
) -> Rim | None:
    """仅复用直线检测，不加载诊断外参。四条边必须在本帧重新拟合。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    for view in (gray, cv2.createCLAHE(clipLimit=2).apply(gray)):
        proposal = guide if guide is not None else live_xyz.locate_rim(view, detector)
        if proposal is None:
            continue
        points = positions.find_rim(view, proposal, detector)
        if points is None:
            continue
        xy = np.array(
            [camera.pixel_to_base(p, height_mm=height_mm, image_wh=(640, 480))[:2] * 1000 for p in points]
        )
        edges = np.roll(xy, -1, axis=0) - xy
        lengths = np.linalg.norm(edges, axis=1)
        sides = sorted((lengths[:2] + lengths[2:]) / 2)
        if not (61 <= sides[0] <= 94 and 86 <= sides[1] <= 123):
            continue
        unit = edges / lengths[:, None]
        if (
            np.max(abs(lengths[:2] - lengths[2:])) > 9
            or np.max(abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1))) > 0.15
        ):
            continue
        return Rim(points, xy, height_mm)
    return None


def observe(
    camera: TopCalibration,
    frames: Sequence[np.ndarray],
    height_mm: float,
    *,
    snapshot: bool = False,
    until: Until = "place",
    rim_samples: list[list[list[float]] | None] | None = None,
) -> Scene:
    """六帧都要确认方块。仅投放要求连续确认框口，单张历史照片只供复盘。"""
    if len(frames) != (1 if snapshot else FRAMES):
        raise ValueError(f"选块需要 {FRAMES} 帧主摄原图")
    groups = [candidates(camera, frame) for frame in frames]
    rims: list[Rim] = []
    for frame in frames:
        current = detect_rim(camera, frame, height_mm, rims[0].pixels if rims else None)
        if current is None and rims:
            # 原引导线可能偏在边沿一侧，用同一张图全局重找，不能用上一帧冒充命中。
            current = detect_rim(camera, frame, height_mm)
        if rim_samples is not None:
            rim_samples.append(current.xy.tolist() if current is not None else None)
        if current is not None:
            rims.append(current)
    if until == "place" and rims:
        if len(rims) < len(frames):
            raise ValueError(f"投放需要连续识别白框，本次仅 {len(rims)}/{len(frames)} 帧，请露出框口四边")
        for current in rims[1:]:
            rims[0].check(current)
    # 按当帧框沿补检，再做原有六帧一一匹配。任何一帧发现未解释占用都要保留。
    warnings = []
    if rims and len(rims) == len(frames):
        for group, frame, rim in zip(groups, frames, rims, strict=True):
            extra, unknown = interior.inspect(camera, frame, rim, group)
            group.extend(extra)
            warnings.append(unknown)
    unresolved = interior.summarize(warnings)
    first = sorted(groups[0], key=lambda c: tuple(c.pixel))
    samples = [match(first, group) for group in groups]
    cubes = []
    for hits in zip(*samples, strict=True):
        if any(distance(a, b) > 2 for a in hits for b in hits):
            raise ValueError("方块位置波动超过 2 mm")
        cubes.append(
            Cube(
                np.median([c.top_mm for c in hits], axis=0),
                np.median([c.pixel for c in hits], axis=0),
                max(c.fit_px for c in hits),
            )
        )
    scene = Scene.classify(cubes, rims[:1] if until == "place" else rims)
    return replace(scene, unresolved=unresolved)


def annotate(
    image: np.ndarray,
    scene: Scene,
    scores: list[dict] | None = None,
    *,
    target: Cube | None = None,
    slot: np.ndarray | None = None,
) -> np.ndarray:
    """不传评分时只标注原图，抓放规划传入评分时另绘制选块面板。"""
    view = image.copy()
    labels = {"selected": "本轮目标", "alternative": "备选", "rejected": "跳过", "not_evaluated": "未规划"}
    colors = {
        "selected": (95, 235, 163),
        "alternative": (255, 195, 78),
        "rejected": (255, 121, 110),
        "not_evaluated": (186, 197, 210),
    }
    status = (
        {row["id"]: row["status"] for row in scores}
        if scores is not None
        else dict.fromkeys(range(1, len(scene.outside) + 1), "not_evaluated")
    )
    if scene.rim:
        cv2.polylines(view, [np.int32(scene.rim.pixels)], True, (255, 160, 0), 2)
    for i, c in enumerate((*scene.outside, *scene.inside), 1):
        inside = i > len(scene.outside)
        color = (180, 140, 110) if inside else colors[status[i]][::-1]
        x, y = np.rint(c.pixel).astype(int)
        cv2.circle(view, (x, y), 20, (34, 29, 21), 4, cv2.LINE_AA)
        cv2.circle(view, (x, y), 20, color, 2, cv2.LINE_AA)
        if inside and scene.unresolved:
            # 框内粘连时，IN 标签容易覆盖其它块的中心和分割标记。
            cv2.drawMarker(view, (x, y), (255, 224, 104), cv2.MARKER_CROSS, 12, 2)
            continue
        text = "IN" if inside else f"{i}{' S' if c is target else ''}"
        width = cv2.getTextSize(text, 0, 0.52, 1)[0][0]
        left = np.clip(x - width // 2, 5, view.shape[1] - width - 5)
        base = y - 24 if y >= 43 else y + 36
        cv2.rectangle(view, (left - 4, base - 14), (left + width + 4, base + 4), (34, 29, 21), -1)
        cv2.putText(view, text, (left, base), 0, 0.52, color, 1, cv2.LINE_AA)
    for region in scene.unresolved:
        x, y, w, h = region.box_px
        amber = (42, 182, 255)
        cv2.rectangle(view, (x - 2, y - 2), (x + w + 1, y + h + 1), amber, 2)
        for point in region.pair_px:
            cv2.drawMarker(view, point, amber, cv2.MARKER_CROSS, 12, 2)
        label = "2?" if region.pair_px else "?"
        base = y - 7 if y > 24 else y + h + 18
        cv2.rectangle(view, (x - 2, base - 15), (x + 24, base + 3), (34, 29, 21), -1)
        cv2.putText(view, label, (x, base), 0, 0.55, amber, 1, cv2.LINE_AA)
    if slot is not None:
        x, y = np.rint(slot).astype(int)
        cv2.drawMarker(view, (x, y), (255, 120, 20), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, "B", (x + 8, y - 8), 0, 0.6, (255, 90, 20), 2)
    if scores is None:
        return view
    face = _cjk_font(15, False)
    title = _cjk_font(19, True)
    if face is None or title is None:
        return view
    from PIL import Image, ImageDraw

    lines = [_lines(r.get("reason", ""), face, 309) if r.get("reason") else [] for r in scores]
    height = max(
        view.shape[0], 107 + 33 * bool(scene.unresolved) + sum(73 + 21 * len(message) for message in lines)
    )
    width = view.shape[1]
    panel = Image.new("RGB", (width + 350, height), (18, 26, 38))
    panel.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
    draw = ImageDraw.Draw(panel)
    x = width + 20
    draw.text((x, 12), "主摄选块" if target else "当前没有可行路线", font=title, fill="white")
    draw.text(
        (x, 44),
        f"框外 {len(scene.outside)} 块    {scene.inside_label}" + ("    B 为投放点" if slot is not None else ""),
        font=face,
        fill="#C0CEDF",
    )
    y = 81
    if scene.unresolved:
        draw.text((x, y), "橙框内数量待核对，暂停投放", font=face, fill="#FFBC52")
        y += 33
    for row, reason in zip(scores, lines, strict=True):
        draw.line((x, y - 7, x + 309, y - 7), fill="#344558")
        draw.text((x, y), f"#{row['id']}   {labels[row['status']]}", font=title, fill=colors[row["status"]])
        draw.text((x + 215, y + 4), f"得分 {row['score']:.3f}", font=face, fill="#D6E4F0")
        px, py = row["cube_mm"][:2]
        draw.text((x, y + 30), f"底座 XY   {px:.1f},  {py:.1f} mm", font=face, fill="#C0CEDF")
        y += 52
        for line in reason:
            draw.text((x, y), line, font=face, fill="#FFD6CA")
            y += 21
        y += 21
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
