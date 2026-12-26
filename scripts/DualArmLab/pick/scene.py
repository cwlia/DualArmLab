"""主摄场景。每次重新检测，跨帧用空间邻近关联，禁止靠轮廓返回顺序跟踪。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..calibration import live_xyz, positions
from ..calibration.preview_text import _cjk_font, _lines
from ..hover_vision import DEFAULT_FIT_PX, FRAMES, SIDE_MM, Cube, candidates, stable_yaw
from . import interior
from .self_parts import self_boxes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..vision_calibration import TopCalibration
    from .plan import Until


VALIDATION_OUTSIDE_FIT_PX = 1.5  # 仅标定验证的框外独立单块，含弱光补检。
MIN_GAP = 48.0  # 张爪所需的平面净空，单位 mm。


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
    blue: bool = False

    def clearance(self, xy: np.ndarray) -> float:
        """正值在框内，负值在框外。保守留出圆角和边沿。"""
        return cv2.pointPolygonTest(np.float32(self.xy), tuple(map(float, xy[:2])), True)

    def check(self, other: Rim, tolerance: float = 5) -> None:
        """投放需要稳定的框位。检测差异本身不能证明实物移动。"""
        deviation = np.linalg.norm(self.xy - _align(other.xy, self.xy), axis=1)
        if self.blue != other.blue:
            raise ValueError("投放框颜色识别不一致，请检查遮挡")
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
    # 在台面及方块顶面反投影像素包围框，取两者凸包作为保守占用范围。
    obstacles: tuple[np.ndarray, ...] = ()

    # 识别出机身不等于看到下方桌面。规划和复拍必须保留原投影范围。
    self_occlusions: tuple[np.ndarray, ...] = ()

    @property
    def exclusions(self) -> tuple[np.ndarray, ...]:
        return self.obstacles + self.self_occlusions

    def slots(self) -> list[np.ndarray]:
        return self.rim.slots(self.inside, len(self.outside) > 1) if self.rim else []

    def obstacle_gap(self, xy: np.ndarray) -> float:
        point = tuple(map(float, xy[:2]))
        return min((-cv2.pointPolygonTest(poly, point, True) for poly in self.exclusions), default=math.inf)

    @property
    def inside_label(self) -> str:
        if not self.unresolved:
            return f"框内 {len(self.inside)} 块"
        if all(region.pair_px for region in self.unresolved):
            estimate = len(self.inside) + 2 * len(self.unresolved)
            return f"框内约 {estimate} 块（确认 {len(self.inside)}，有粘连）"
        return f"框内确认 {len(self.inside)} 块，另有不明占用"

    def require_resolved(self) -> None:
        if self.obstacles:
            raise ValueError("框外有未确认的方块轮廓，暂停投放与计数，请检查贴靠或遮挡")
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
        """悬停和抓取只需避开投放框。用两次所见的全部轮廓重新划分框内外，保留原方块对象。"""
        rims = self.rims + fresh.rims
        obstacles = self.obstacles + fresh.obstacles
        occlusions = self.self_occlusions + fresh.self_occlusions
        return (
            replace(
                Scene.classify(self.outside + self.inside, rims),
                unresolved=self.unresolved,
                obstacles=obstacles,
                self_occlusions=occlusions,
            ),
            replace(
                Scene.classify(fresh.outside + fresh.inside, rims),
                unresolved=fresh.unresolved,
                obstacles=obstacles,
                self_occlusions=occlusions,
            ),
        )

    def number(self, cube: Cube) -> int:
        """序号仅对应本次成像，重拍后按物理位置重新关联。"""
        return next(i for i, c in enumerate(self.outside, 1) if c is cube)

    def check_rim(self, fresh: Scene) -> None:
        """投放前对比独立定位的框口。仅避障时两组方块已按同一组框沿分类。"""
        if self.rim is fresh.rim:
            return
        if (self.rim is None) != (fresh.rim is None):
            raise ValueError("投放框（白框或蓝框）可见性发生变化")
        if self.rim is not None and fresh.rim is not None:
            self.rim.check(fresh.rim)

    def check(self, fresh: Scene, *, until: Until = "place") -> list[Cube]:
        """返回按原顺序排列的复拍目标，禁止重新选块。"""
        if until == "place":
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
            raise ValueError("撤离后没有看到完整投放框（白框或蓝框），放置待核对")
        self.rim.check(fresh.rim)
        match([c for c in self.outside if c is not target], fresh.outside, 4)
        new = [c for c in fresh.inside if all(distance(c, old) > 5 for old in self.inside)]
        if len(new) != 1:
            raise ValueError("框内没有唯一新增方块，放置待核对")
        match(self.inside, [c for c in fresh.inside if c is not new[0]], 5)
        return new[0]


def _verified_rim(camera, gray, points, height):
    from .box_review import _gripper_plate
    from .rim_check import plane

    xy = plane(camera, points, height)
    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(edges, axis=1)
    sides = sorted((lengths[:2] + lengths[2:]) / 2)
    if not (61 <= sides[0] <= 94 and 86 <= sides[1] <= 123):
        return None
    unit = edges / lengths[:, None]
    if (
        np.max(abs(lengths[:2] - lengths[2:])) > 9
        or np.max(abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1))) > 0.15
        or _gripper_plate(gray, points)
    ):
        return None
    return Rim(points, xy, height)


def blue_rim(camera, image, height, guide=None):
    """蓝色仅提供搜索初值。蓝盒疑似存在但四边未通过复核时，不用灰度兜底。"""
    from .rim_check import plane, project

    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        return False, None
    b, g, r = cv2.split(image)
    mask = (cv2.subtract(b, cv2.max(g, r)) >= 16).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    proposals = [c for c in contours if cv2.contourArea(c) >= 4000]
    if len(proposals) != 1:
        return bool(proposals), None
    hull = cv2.convexHull(proposals[0])[:, 0]
    if len(hull) < 4 or (hull < 2).any() or (hull >= [638, 478]).any():
        return True, None
    xy = plane(camera, hull, height)
    rect = cv2.minAreaRect(xy.astype(np.float32))
    seed = project(camera, cv2.boxPoints(rect).astype(float), height + camera.table_d_m * 1000)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    points = positions.find_rim(gray, seed, detector)
    if points is None:
        # 色度边界可能因采样扩展约半个像素，微收初值后仍需独立拟合全部边。
        points = positions.find_rim(gray, 0.99 * seed + 0.01 * seed.mean(0), detector)
    if points is not None:
        rim, retry = _blue_edges(camera, gray, mask, points, height, guide)
        if not retry:
            return True, rim
    # 缩放可能截断斜边或让内侧采样落在提手孔上。用同帧原分辨率重拟合四边，
    # 两次均有解时，每个角点的轴向差异限于 find_rim 的线段搜索带宽。
    native = positions.find_rim(gray, seed, cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1.0))
    if native is None or (points is not None and np.max(abs(native - points)) > 2.7):
        return True, None
    rim, _ = _blue_edges(camera, gray, mask, native, height, guide)
    return True, rim


def _blue_edges(camera, gray, mask, points, height, guide) -> tuple[Rim | None, bool]:
    """返回通过全部检查的框沿，以及是否允许在同帧重拟合。"""
    if (points < 2).any() or (points >= [638, 478]).any():
        return None, False
    if guide is not None:
        points = _align(points, guide)
        if np.linalg.norm(points - guide, axis=1).max() > 7:
            return None, False
    # 逐边检查内蓝外非蓝，排除遮挡、桌面投影和仅靠局部边线的误拟合。
    t = np.linspace(0.18, 0.82, 32)[None, :, None]
    edge = points[:, None] * (1 - t) + np.roll(points, 1, axis=0)[:, None] * t
    delta = 0.07 * (points.mean(0) - edge)
    inner = np.rint(edge + delta).astype(int)
    outer = np.rint(edge - delta).astype(int)
    for px in (inner, outer):
        if (px < 0).any() or (px >= [640, 480]).any():
            return None, False
    outside_ok = np.mean(mask[outer[..., 1], outer[..., 0]] == 0, axis=1)
    if np.min(outside_ok) < 0.75:
        return None, False
    inside_ok = np.mean(mask[inner[..., 1], inner[..., 0]] == 1, axis=1)
    # 至少两条边的蓝色内壁与相邻盒底存在亮度差，拒绝均匀蓝色平面。
    levels = []
    for depth in (1, 6):
        x, y = np.rint(edge + depth * delta).astype(int).transpose(2, 0, 1)
        levels.append(np.ma.median(np.ma.masked_where(mask[y, x] == 0, gray[y, x]), axis=1).filled(0.0))
    if np.count_nonzero((levels[1] > 0) & (abs(levels[0] - levels[1]) >= 6)) < 2:
        return None, False
    rim = _verified_rim(camera, gray, points, height)
    if rim is None:
        return None, False
    if np.min(inside_ok) < 0.75:
        # 仅在外侧全非蓝且内侧总共只差一个采样点时复查。第二次仍需每边至少 75%。
        deficit = np.maximum(0.75 - inside_ok, 0).sum()
        return None, bool(np.all(outside_ok == 1) and deficit <= 1 / t.shape[1])
    return replace(rim, blue=True), False


def detect_rim(
    camera: TopCalibration, image: np.ndarray, height_mm: float, guide: np.ndarray | None = None
) -> Rim | None:
    """在当前帧重新拟合四条边。引导框只提供初值，不沿用旧坐标。"""
    seen, blue = blue_rim(camera, image, height_mm, guide)
    if seen:
        return blue
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    if guide is not None:
        # 抬起后的框沿复核也要使用与选块相同的高度和侧壁方向。引导点只限定搜索范围。
        from .rim_check import plane

        seed = Rim(guide, plane(camera, guide, height_mm), height_mm)
        checked = _top_rim(camera, image, height_mm, seed)
        if checked is not None:
            return checked
    for view in (gray, cv2.createCLAHE(clipLimit=2).apply(gray)):
        proposal = guide if guide is not None else live_xyz.locate_rim(view, detector)
        if proposal is None:
            continue
        points = positions.find_rim(view, proposal, detector)
        if points is None:
            continue
        rim = _verified_rim(camera, gray, points, height_mm)
        if rim is not None:
            return rim
    return None


def _top_rim(camera, frame, height, guide):
    """两组对边在实际高度平面重新拟合，独立检查四边、侧壁方向和上沿尺寸。"""
    from . import box_review as br
    from .rim_check import RIM_PRIOR_MM

    if np.array_equal(frame[:, :, 0], frame[:, :, 2]):
        return None  # 无色差信息时只能使用原有直线复核。
    result = br.refine(camera, frame, height, guide)
    if result is None:
        return None
    rim, _, score = result
    sides = sorted(np.linalg.norm(np.roll(rim.xy, 1, axis=0) - rim.xy, axis=1)[:2])
    if score < 40 or np.max(np.abs(np.array(sides) - RIM_PRIOR_MM)) > 5:
        return None
    if br._wall_score(camera, frame, rim) < 8:
        return None
    return rim


def observe(
    camera: TopCalibration,
    frames: Sequence[np.ndarray],
    height_mm: float,
    *,
    snapshot: bool = False,
    until: Until = "place",
    rim_samples: list[list[list[float]] | None] | None = None,
    validation: bool = False,
    act_slots: bool = False,
    validation_guide: Rim | None = None,
) -> Scene:
    """六帧都要确认方块。仅投放要求连续确认框口，单张历史照片只供复盘。"""
    if len(frames) != (1 if snapshot else FRAMES):
        raise ValueError(f"选块需要 {FRAMES} 帧主摄原图")
    if act_slots and (validation or until != "place"):
        raise ValueError("ACT 空位模式只支持正式取放")
    if validation:
        from .validation_rim import series

        if until != "place":
            raise ValueError("标定验证仅支持装盒")
        samples = series(camera, frames, height_mm, validation_guide)
        # 放宽的候选必须明确在所有框沿外。框内计数、框边和正式流程保留原阈值。
        groups = [
            [
                c
                for c in candidates(camera, frame, max_fit_px=VALIDATION_OUTSIDE_FIT_PX)
                if c.fit_px < DEFAULT_FIT_PX
                or all(r is not None and r.clearance(c.top_mm) < -SIDE_MM for r in samples)
            ]
            for frame in frames
        ]
    else:
        groups, samples = scan_frames(camera, frames, height_mm, until)
    if rim_samples is not None:
        rim_samples.extend(r.xy.tolist() if r is not None else None for r in samples)
    return assemble(
        camera, frames, groups, [r for r in samples if r is not None], until,
        validation=validation, act_slots=act_slots,
    )


def scan_frames(camera, frames, height_mm, until):
    """各阶段共享原始候选和逐帧框位，不共享方块分类结论。"""
    return [candidates(camera, frame) for frame in frames], rim_series(camera, frames, height_mm, until)


def rim_series(camera, frames, height_mm, until):
    """只选择完整的一次拟合序列，不从多组里拼接命中帧。"""
    from . import box_review

    blue = [blue_rim(camera, frame, height_mm) for frame in frames]
    if any(seen for seen, _ in blue):
        return [rim for _, rim in blue]
    samples = []
    rims: list[Rim] = []
    # 一旦采用彩色侧壁证据，后续帧不能再切回可能位于盒底的线段。
    alternative = None
    tried_median = False
    use_top = False
    seed = None
    for i, frame in enumerate(frames):
        current = None
        if until == "place" and (i == 0 or use_top):
            current = _top_rim(camera, frame, height_mm, seed)
            if i == 0:
                seed = current
                # 首帧全局搜索可能锁在盒底。用后续帧提供上沿初值，再独立复核首帧。
                if seed is None and not np.array_equal(frame[:, :, 0], frame[:, :, 2]):
                    for other in frames[1:]:
                        if np.array_equal(frame, other):
                            continue
                        seed = _top_rim(camera, other, height_mm, None)
                        if seed is not None:
                            current = _top_rim(camera, frame, height_mm, seed)
                            break
                use_top = seed is not None
            elif current is None and use_top:
                # 仅替换搜索起点。每一帧仍需独立找到上沿，不能把中值图当本帧结果。
                if not tried_median:
                    tried_median = True
                    if not all(np.array_equal(frames[0], f) for f in frames[1:]):
                        median = np.median(frames, axis=0).astype(np.uint8)
                        alternative = _top_rim(camera, median, height_mm, None)
                if alternative is not None:
                    current = _top_rim(camera, frame, height_mm, alternative)
        if not use_top:
            current = detect_rim(camera, frame, height_mm, rims[0].pixels if rims else None)
        if current is None and rims and not use_top:
            # 原引导线可能偏在边沿一侧，用同一张图全局重找，不能用上一帧冒充命中。
            current = detect_rim(camera, frame, height_mm)
        samples.append(current)
        if current is not None:
            rims.append(current)
    if until == "place" and len(rims) < len(frames):
        refined = box_review.refit_series(camera, frames, height_mm)
        if sum(r is not None for r in refined) > len(rims):
            return refined
    return samples


def _footprints(camera: TopCalibration, boxes: set[tuple[int, int, int, int]]) -> tuple[np.ndarray, ...]:
    from .rim_check import plane

    obstacles = []
    for x, y, w, h in sorted(boxes):
        pixels = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)
        footprint = np.vstack([plane(camera, pixels, z) for z in (0, SIDE_MM)])
        if not np.isfinite(footprint).all():
            raise ValueError("未知障碍物无法投影，暂停规划")
        obstacles.append(cv2.convexHull(footprint.astype(np.float32)))
    return tuple(obstacles)


def grasp_candidates(camera, frames, groups, rims):
    """只报告六帧独立可见的框外单块，不用框内计数，也不代表张爪或轨迹可行。"""
    from ..hover_vision import fit_contour
    from .box_review import _separate
    from .cluster_fit import outside_obstacles

    if len(frames) != FRAMES:
        raise ValueError(f"选块需要 {FRAMES} 帧主摄原图")
    if len(rims) < 2:
        raise ValueError("缺少可复核框沿，无法确认框外目标")
    for rim in rims[1:]:
        rims[0].check(rim)
    tracks = []
    boxes = set()
    for frame, group in zip(frames, groups, strict=True):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 只补充分离的完整轮廓。成团估数、紫圈和被盒沿裁掉的轮廓都不能用。
        hits = list(group)
        for c in cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            if not 270 <= cv2.contourArea(c) <= 1350 or not all(_separate(c, r) for r in rims):
                continue
            cube = fit_contour(camera, c, gray, 60)
            if cube is not None and all(distance(cube, b) > SIDE_MM * 0.8 for b in hits):
                hits.append(cube)
        boxes.update(outside_obstacles(frame, hits, rims))
        tracks.append([c for c in hits if all(r.clearance(c.top_mm) < -SIDE_MM for r in rims)])
    stable = []
    guard = Scene((), (), None, obstacles=_footprints(camera, boxes))
    for cube in tracks[0]:
        matches = [[other for other in row if distance(cube, other) <= 2] for row in tracks]
        if not all(len(row) == 1 for row in matches):
            continue
        hits = [row[0] for row in matches]
        if all(guard.obstacle_gap(c.top_mm) >= MIN_GAP for c in hits) and all(
            distance(a, b) <= 2 for a in hits for b in hits
        ):
            stable.append(np.median([c.pixel for c in hits], axis=0).tolist())
    return stable


def placement_scene(camera, frames, groups, rims):
    """只检查框口和内部占用。即使桌面上已经没有目标也能复核投放区。"""
    if len(frames) != FRAMES or len(rims) != FRAMES:
        raise ValueError("投放需要连续六帧完整投放框（白框或蓝框）")
    inside = []
    for group in groups:
        row = []
        for cube in group:
            gaps = [r.clearance(cube.top_mm) for r in rims]
            if min(gaps) >= SIDE_MM / 2:
                row.append(cube)
            elif max(gaps) >= -SIDE_MM:
                raise ValueError("方块与框边过近，无法确认占用")
        inside.append(row)
    observed = assemble(camera, frames, inside, rims, "place", inside_only=True)
    observed.require_resolved()
    return observed


def assemble(camera, frames, groups, rims, until, *, inside_only=False, validation=False, act_slots=False):
    """在副本中补检与匹配，避免一个检查的结果污染另一个。"""
    groups = [list(group) for group in groups]
    if act_slots and (validation or inside_only or until != "place" or not rims):
        raise ValueError("ACT 空位取放需要完整盒口和框外目标检测")
    if validation:
        from .validation import RimNotReadyError, check_burst

        if until != "place":
            raise ValueError("标定验证仅支持装盒")
        if not rims or len(rims) < len(frames):
            raise RimNotReadyError(f"标定验证需要识别完整框口，本批仅 {len(rims)}/{len(frames)} 帧")
        try:
            check_burst(rims)
        except ValueError as exc:
            raise RimNotReadyError(f"框口 {len(rims)}/{len(frames)} 帧可见，稳定性未通过。{exc}") from exc
    elif until == "place" and rims:
        if len(rims) < len(frames):
            raise ValueError(f"投放需要连续识别投放框（白框或蓝框），本次仅 {len(rims)}/{len(frames)} 帧，请露出框口四边")
        for current in rims[1:]:
            rims[0].check(current)
    # 按当帧框沿补检，再做原有六帧一一匹配。任何一帧发现未解释占用都要保留。
    from .cluster_fit import outside_obstacles, recover

    warnings = []
    components = []
    boxes = set()
    if rims and len(rims) == len(frames):
        for group, frame, rim in zip(groups, frames, rims, strict=True):
            rejected = []
            if until == "place":
                more, rejected = recover(
                    camera,
                    frame,
                    rim,
                    group,
                    inside_only=inside_only,
                    outside_only=validation or act_slots,
                    outside_fit_px=VALIDATION_OUTSIDE_FIT_PX if validation else DEFAULT_FIT_PX,
                )
                group.extend(more)
            boxes.update(rejected)
            if not validation and not act_slots:
                extra, unknown = interior.inspect(camera, frame, rim, group)
                group.extend(extra)
                warnings.append(unknown)
            if not validation and rejected:
                components.append(self_boxes(frame, set(rejected)))
    if not inside_only and (until != "place" or not rims):
        for frame, group in zip(frames, groups, strict=True):
            boxes.update(outside_obstacles(frame, group, rims))
    if validation:
        from .validation import build_scene

        # 标定验证保留所有未解释投影，正式流程继续使用六帧机身识别及遮挡检查。
        return build_scene(camera, frames, groups, rims, _footprints(camera, boxes))
    confirmed = set()
    if len(components) == len(frames) == FRAMES and all(len(row) == 2 for row in components):
        # 每帧都须独立认出整套组件，且两处包围框在整组内稳定。
        bounds = np.array([sorted(row) for row in components])
        if np.ptp(bounds, axis=0).max() <= 3:
            confirmed = set.union(*components)
    obstacles = _footprints(camera, boxes - confirmed)
    occlusions = _footprints(camera, confirmed)
    if act_slots:
        from .validation import build_scene

        slots = build_scene(camera, frames, groups, rims, obstacles, act_slots=True)
        return replace(slots, self_occlusions=occlusions)
    unresolved = interior.summarize(warnings)
    cubes = stable_cubes(groups)
    scene = Scene.classify(cubes, rims[:1] if until == "place" else rims)
    return replace(scene, unresolved=unresolved, obstacles=obstacles, self_occlusions=occlusions)


def stable_cubes(groups: Sequence[Sequence[Cube]]) -> tuple[Cube, ...]:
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
                stable_yaw(hits),
            )
        )
    return tuple(cubes)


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
        f"框外 {len(scene.outside)} 块    {scene.inside_label}"
        + ("    B 为投放点" if slot is not None else ""),
        font=face,
        fill="#C0CEDF",
    )
    y = 81
    if scene.unresolved:
        warning = "橙框计数待核对，绿色为可投中心" if slot is not None else "橙框内数量待核对，暂停投放"
        draw.text((x, y), warning, font=face, fill="#FFBC52")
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
