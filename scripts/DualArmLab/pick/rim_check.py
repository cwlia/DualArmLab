"""白框与框内黑块只读对照。输出观测证据，不产生运动或投放授权。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..calibration import capture, core, live_xyz, positions, visual
from ..geometry import transform
from ..hover_vision import candidates
from ..vision_calibration import Intrinsics, TopCalibration
from .scene import Rim, detect_rim

DICTS = {"aruco": cv2.aruco.DICT_4X4_50, "april": cv2.aruco.DICT_APRILTAG_36h11}
IDS = (21, 22)
# 来自 C01 旧图的内口轮廓估计，仅用于搜索边缘，不作真值或运动依据。
RIM_PRIOR_MM = (82.0, 104.0)


def current_result(top: tuple) -> Path:
    """核实本轮联合标定的板位、两台相机和文件摘要，仅供只读复核。"""
    root, setup, _, sha = top
    pointer = root / "joint_capture.yaml"
    visual.need(pointer.is_file(), "本轮没有联合采集记录")
    data = core.read_yaml(pointer)
    visual.need(
        data["status"] == "ready" and data["batch"] == setup["setup_id"] and data["top_sha256"] == sha,
        "本轮联合采集未完成或主摄参数已变",
    )
    wrist = visual.calibration("wrist", data["wrist_round"])
    visual.need(wrist[3] == data["wrist_sha256"], "腕摄内参已变")
    parent = wrist[0] / "手眼标定"
    folder = (parent / data["session"] / data["result"]).resolve()
    visual.need(
        folder.parent.parent == parent.resolve()
        and core.digest(folder / "top_to_base.candidate.yaml") == data["sha256"],
        "联合结果路径或摘要已改变",
    )
    return folder


def board_camera(number: int | None, result: Path | None = None) -> tuple[TopCalibration, dict, dict]:
    """仅在板坐标系比较同一帧的算法。不得传给执行器。"""
    root, setup, intr, sha = visual.calibration("top", number)
    if result is None:
        pose = positions.load_pose(root, setup, sha)
        matrix = core.numeric(pose["T_board_from_camera"], (4, 4)).copy()
        matrix[:3, 3] /= 1000
    else:
        data = core.read_yaml(result / "top_to_base.candidate.yaml")
        visual.need(
            data["top_sha256"] == sha
            and data["batch"] == setup["setup_id"]
            and data["length_unit"] == "m"
            and data["allowed_for_motion"] is False,
            "联合结果与主摄不匹配",
        )
        matrix = np.linalg.inv(transform(data["T_camera_board"], "T_camera_board"))
    optical = Intrinsics(
        setup["setup_id"],
        "board-only",
        "real",
        np.array(intr["camera_matrix"]),
        np.array(intr["distortion_coefficients"]),
    )
    return TopCalibration(optical, matrix, np.array([0.0, 0.0, 1.0]), 0.0, None), setup, intr


def project(camera: TopCalibration, xy: np.ndarray, height: float) -> np.ndarray:
    inverse = np.linalg.inv(camera.t_base_camera)
    k = camera.intrinsics
    p = np.column_stack((xy.reshape(-1, 2), np.full(xy.size // 2, height)))
    return cv2.projectPoints(
        p, cv2.Rodrigues(inverse[:3, :3])[0], inverse[:3, 3] * 1000, k.matrix, k.distortion
    )[0].reshape(xy.shape)


def plane(camera: TopCalibration, pixels: np.ndarray, height: float) -> np.ndarray:
    return np.array(
        [camera.pixel_to_base(p, height_mm=height, image_wh=(640, 480))[:2] * 1000 for p in pixels]
    )


def marker_groups(gray: np.ndarray, family: str) -> dict[int, list[np.ndarray]]:
    dictionary = cv2.aruco.getPredefinedDictionary(DICTS[family])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    groups: dict[int, list[np.ndarray]] = {key: [] for key in IDS}
    for q, code in zip(corners, [] if ids is None else ids.ravel(), strict=True):
        if int(code) in groups:
            groups[int(code)].append(q.reshape(4, 2))
    return groups


def unique_pair(groups: dict[int, list[np.ndarray]]) -> np.ndarray:
    result = []
    for code in IDS:
        matches = groups[code]
        if len(matches) != 1:
            raise ValueError(f"需要唯一的方向码 {code}")
        q = matches[0]
        if np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)) < 14:
            raise ValueError("方向码过小")
        result.append(q)
    return np.array(result)


def tags(gray: np.ndarray, family: str) -> np.ndarray:
    return unique_pair(marker_groups(gray, family))


def tag_guide(camera: TopCalibration, gray: np.ndarray, height: float, family: str, long: float) -> tuple:
    """相同尺寸双码贴在短边中央外侧的水平耳片，两码关于内框中心对称。"""
    q = plane(camera, tags(gray, family).reshape(-1, 2), height).reshape(2, 4, 2)
    return pair_pose(q, long)


def pair_pose(q: np.ndarray, long: float) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.linalg.norm(q - np.roll(q, 1, axis=1), axis=2)
    if sizes.max() > 1.2 * sizes.min():
        raise ValueError("两个码尺寸或安装平面不一致")
    centres = q.mean(axis=1)
    v = centres[1] - centres[0]
    length = np.linalg.norm(v)
    if not long + sizes.min() <= length <= long + 100:
        raise ValueError("两个码间距与框不符")
    return centres.mean(axis=0), v / length


def guide(camera: TopCalibration, gray: np.ndarray, height: float, size: tuple) -> tuple | None:
    detector = cv2.createLineSegmentDetector()
    for image in (gray, cv2.createCLAHE(clipLimit=2).apply(gray)):
        quad = live_xyz.locate_rim(image, detector)
        if quad is None:
            continue
        xy = plane(camera, quad, height)
        edges = np.roll(xy, -1, axis=0) - xy
        axes = edges[:2] - edges[2:]
        v = axes[np.argmax(np.linalg.norm(axes, axis=1))]
        return xy.mean(axis=0), v / np.linalg.norm(v)
    # 斜拍时像素边长和夹角不再可靠。用两条实际间距吻合的长边提出候选，
    # 仍须由当前帧四个方向的独立灰度跃变确认。
    found = detector.detect(gray)[0]
    if found is None:
        return None
    lines = found.reshape(-1, 2, 2)
    lengths = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    lines = lines[(lengths >= 32) & (lengths < 185)]
    lines = lines[np.all((lines >= 2) & (lines < [638, 478]), axis=(1, 2))]
    if not len(lines):
        return None
    segments = plane(camera, lines.reshape(-1, 2), height).reshape(-1, 2, 2)
    diff = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(diff, axis=1)
    centres = segments.mean(axis=1)
    axes = diff / lengths[:, None]
    cost = np.inf
    selected = None
    for j in np.flatnonzero((lengths >= size[1] * 0.32) & (lengths <= size[1] * 1.12)):
        for k in range(j):
            if not size[1] * 0.32 <= lengths[k] <= size[1] * 1.12:
                continue
            cosine = axes[j] @ axes[k]
            if abs(cosine) < 0.993:
                continue
            v = axes[j] + np.sign(cosine) * axes[k]
            v /= np.linalg.norm(v)
            delta = centres[j] - centres[k]
            gap = abs(abs(delta @ [v[1], -v[0]]) - size[0])
            offset = abs(delta @ v)
            if gap > 7 or offset > size[1] * 0.55:
                continue
            error = gap + 0.1 * offset - 0.05 * (lengths[j] + lengths[k])
            if error < cost:
                selected = ((centres[j] + centres[k]) / 2, v)
                cost = error
    return selected


def _edge_pair(view: np.ndarray, span: float, extent: float) -> tuple[float, float, float] | None:
    """按毫米取样。联合选择相对的两条边，排除底部、外壁与阴影的孤立强边。"""
    half = int(extent * 0.34)
    stripe = view[:, 80 - half : 81 + half].astype(float)
    diff = stripe[2:] - stripe[:-2]
    contrast = np.maximum(np.clip(diff, 0, 25).mean(1), np.clip(-diff, 0, 25).mean(1))
    loc = np.arange(len(contrast)) - 79
    left = np.where((abs(loc + span / 2) <= 24) & (contrast >= 4))[0]
    right = np.where((abs(loc - span / 2) <= 24) & (contrast >= 4))[0]
    if not len(left) or not len(right):
        return None
    mismatch = right - left[:, None] - span
    midpoint = (loc[right] + loc[left, None]) / 2
    strength = np.minimum(contrast, 16)
    quality = strength[left, None] + strength[right] - 1.8 * abs(mismatch) - 0.12 * abs(midpoint)
    a, b = np.unravel_index(quality.argmax(), quality.shape)
    if abs(mismatch[a, b]) > 5 or quality[a, b] < 10:
        return None
    return float(quality[a, b]), float(loc[left[a]]), float(loc[right[b]])


def refine(
    camera: TopCalibration,
    image: np.ndarray,
    height: float,
    size: tuple[float, float],
    family: str | None = None,
) -> Rim | None:
    """按已知框口尺寸在去畸变的高度平面核对四条边。标记只能提供初始位置。"""
    short, long = size
    if not (61 <= short <= 94 and 86 <= long <= 123 and short < long):
        raise ValueError("请按短边、长边输入团队白框内口尺寸 (mm)")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if family:
        centre, axis = tag_guide(camera, gray, height, family, long)
    else:
        proposal = guide(camera, gray, height, size)
        if proposal is None:
            # 缓和压缩和量化噪声，只生成初值。边缘证据仍取本帧原图。
            proposal = guide(camera, cv2.GaussianBlur(gray, (3, 3), 1), height, size)
        if proposal is None:
            return None
        centre, axis = proposal
    basis = np.array([[axis[1], -axis[0]], axis])
    grid = np.indices((161, 161))[::-1].transpose(1, 2, 0) - 80.0
    uv = project(camera, grid @ basis + centre, height).astype(np.float32)
    # 画幅外不造黑边。最终四角还要逐一核对。
    patch = cv2.remap(gray, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    best = None
    score = -np.inf
    for angle in range(-3 if family else -8, 4 if family else 9):
        m = cv2.getRotationMatrix2D((80, 80), angle, 1)
        rotated = cv2.warpAffine(patch, m, (161, 161), borderMode=cv2.BORDER_REPLICATE)
        a, b = _edge_pair(rotated.T, short, long), _edge_pair(rotated, long, short)
        if a is None or b is None:
            continue
        offset = np.hypot(a[1] + a[2], b[1] + b[2]) / 2
        if family and offset > 4:
            continue
        value = a[0] + b[0] - abs(angle) * 0.05
        if value > score:
            score = value
            best = (
                np.array([[a[1], b[1]], [a[2], b[1]], [a[2], b[2]], [a[1], b[2]]]) @ m[:, :2] @ basis + centre
            )
    if best is None:
        return None
    pixels = project(camera, best, height)
    if (pixels < 2).any() or (pixels >= [638, 478]).any():
        return None
    return Rim(pixels, best, height)


def occupancy(image: np.ndarray, rim: Rim) -> list[dict]:
    """保留接触、部分遮挡的深色连通域。一个连通域不一定是一块。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(rim.pixels).astype(np.int32), 1)
    threshold = np.clip(np.median(gray[mask != 0]) * 0.52, 30, 92)
    dark = (mask & (cv2.medianBlur(gray, 3) < threshold)).astype(np.uint8)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(dark)
    edge = mask - cv2.erode(mask, np.ones((5, 5), np.uint8))
    result = []
    for j in range(1, n):
        x, y, w, h, area = map(int, stats[j])
        if area < 60:
            continue
        clipped = bool(np.any(edge[labels == j]))
        result.append(
            {
                "box_px": [x, y, w, h],
                "centre_px": centres[j].tolist(),
                "area_px": area,
                "touches_rim": clipped,
                "ambiguous": clipped or max(w, h) > 39 or area > 1000 or area < 270 or min(w, h) < 12,
            }
        )
    return result


def inspect_frame(
    camera: TopCalibration,
    image: np.ndarray,
    height: float,
    size: tuple[float, float],
    family: str | None = None,
) -> tuple[dict, np.ndarray]:
    if image is None or image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("使用主摄 640×480 BGR 原图")
    view = image.copy()
    baseline = detect_rim(camera, image, height)
    if baseline:
        cv2.polylines(view, [np.rint(baseline.pixels).astype(np.int32)], True, (205, 115, 245), 1)
    result = {"baseline_found": baseline is not None, "found": False, "allowed_for_motion": False}
    try:
        rim = refine(camera, image, height, size, family)
    except ValueError as exc:
        result["reason"] = str(exc)
        rim = None
    if not rim:
        cv2.putText(view, "NO VERIFIED RIM", (16, 32), 0, 0.7, (0, 150, 255), 2)
        return result, view
    parts = occupancy(image, rim)
    cubes = candidates(camera, image)
    outside = [c for c in cubes if rim.clearance(c.top_mm) < -20]
    inside = [c for c in cubes if rim.clearance(c.top_mm) >= 10]
    result.update(
        found=True,
        rim_xy_mm=rim.xy.tolist(),
        centre_mm=rim.xy.mean(0).tolist(),
        regions=parts,
        fitted_inside=len(inside),
        outside_count=len(outside),
        baseline_inside=None if not baseline else sum(baseline.clearance(c.top_mm) >= 10 for c in cubes),
    )
    if len(outside) == 1:
        result["horizontal_distance_mm"] = float(np.linalg.norm(outside[0].top_mm[:2] - rim.xy.mean(0)))
    cv2.polylines(view, [np.rint(rim.pixels).astype(np.int32)], True, (20, 220, 60), 2, cv2.LINE_AA)
    for p in parts:
        x, y, w, h = p["box_px"]
        color = (0, 167, 255) if p["ambiguous"] else (255, 215, 50)
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        cv2.drawMarker(view, tuple(np.rint(p["centre_px"]).astype(int)), color, cv2.MARKER_CROSS, 10, 1)
    for c in outside:
        cv2.drawMarker(view, tuple(np.rint(c.pixel).astype(int)), (0, 230, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.rectangle(view, (0, 445), (640, 480), (32, 28, 23), -1)
    cv2.putText(
        view,
        f"ROI {len(parts)}   3D fit {len(inside)}   outside {len(outside)}   |   diagnostic only",
        (12, 468),
        0,
        0.55,
        (238, 240, 246),
        1,
        cv2.LINE_AA,
    )
    return result, view


def stability(rows: list[dict]) -> dict:
    """固定场景逐帧独立定位，拒绝使用缺帧平均值来报告稳定性。"""
    hits = [r for r in rows if r["found"]]
    report = {
        "frames": len(rows),
        "baseline_hits": sum(r["baseline_found"] for r in rows),
        "hits": len(hits),
        "stable": False,
        "allowed_for_motion": False,
    }
    if len(rows) < 6 or len(rows) != len(hits):
        return report
    from .scene import _align

    corners = [np.asarray(r["rim_xy_mm"]) for r in rows]
    quads = np.array([_align(q, corners[0]) for q in corners])
    spread = float(np.linalg.norm(quads[:, None] - quads[None, :], axis=-1).max())
    report["corner_spread_mm"] = spread
    centres = [np.array([p["centre_px"] for p in r["regions"]]).reshape(-1, 2) for r in rows]
    if any(len(c) != len(centres[0]) for c in centres):
        return report
    # 此项只判断观测是否稳定，不能认定空框、方块个数或落位成功。
    for c in centres[1:]:
        matches = np.linalg.norm(centres[0][:, None] - c[None, :], axis=-1) <= 3
        if not (np.all(matches.sum(0) == 1) and np.all(matches.sum(1) == 1)):
            return report
    report["stable"] = spread <= 5
    return report


def label_sheet(path: Path) -> None:
    """按 OpenCV 字典生成矢量码。A4 原大打印，黑边 24 mm。"""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
        '<rect width="210" height="297" fill="white"/>',
    ]
    for y, (family, key) in zip((35, 110), DICTS.items(), strict=True):
        dictionary = cv2.aruco.getPredefinedDictionary(key)
        n = dictionary.markerSize + 2
        title = "ArUco 4x4_50" if family == "aruco" else "AprilTag 36h11"
        svg.append(f'<text x="30" y="{y - 10}" font-family="sans-serif" font-size="5">{title} / 24 mm</text>')
        for x, code in zip((48, 138), IDS, strict=True):
            bits = cv2.aruco.generateImageMarker(dictionary, code, n)
            svg.append(f'<g transform="translate({x},{y}) scale({24 / n})" shape-rendering="crispEdges">')
            svg.extend(f'<rect x="{j}" y="{i}" width="1" height="1"/>' for i, j in np.argwhere(bits == 0))
            svg.append(
                f'</g><text x="{x}" y="{y + 36}" font-family="sans-serif" font-size="4">ID {code}</text>'
            )
    svg.append(
        '<path d="M30 188v4m0 -2h100m0 -2v4" stroke="black" stroke-width=".3"/>'
        '<text x="30" y="199" font-family="sans-serif" font-size="4">100 mm / print at 100%</text></svg>'
    )
    with path.open("x", encoding="utf-8") as stream:
        stream.write("".join(svg))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true")
    src.add_argument("--images", type=Path, nargs="+")
    src.add_argument("--sheet", type=Path)
    p.add_argument("--family", choices=DICTS)
    p.add_argument("--top", type=int)
    src_result = p.add_mutually_exclusive_group()
    src_result.add_argument("--joint", action="store_true", help="读取本轮最后完成的联合采集结果")
    src_result.add_argument("--result", type=Path, help="本次联合标定结果目录，仅读取主摄到板的矩阵")
    p.add_argument("--size", type=float, nargs=2, metavar=("SHORT_MM", "LONG_MM"))
    args = p.parse_args()
    if args.sheet:
        label_sheet(args.sheet)
        return
    if args.joint:
        args.result = current_result(visual.calibration("top", args.top))
    camera, setup, intr = board_camera(args.top, args.result)
    size = tuple(args.size or RIM_PRIOR_MM)
    source = "override" if args.size else "historical_visual_prior"
    height = float(setup["box_rim_height_mm"])
    args.top = setup["round_number"]
    dest = visual.ROOT / "图片" / f"第{args.top:03d}次标定" / "reports" / ("rim-check-" + core.stamp())
    dest.mkdir(parents=True)
    results = []

    def record(frame: np.ndarray, source: str) -> None:
        row, view = inspect_frame(camera, frame, height, size, args.family)
        index = len(results) + 1
        capture.save_png(dest / f"view_{index:03d}.png", view)
        results.append(dict(source=source, **row))

    if args.live:
        if "GUI:                           NONE" in cv2.getBuildInformation():
            p.error("当前 OpenCV 无 GUI，请使用图形采集环境")
        from collections import deque

        title = "C01 | AUTO 6 stable frames | Q exit"
        window = deque(maxlen=6)
        with visual.stream(setup, intr) as (read, _):
            cv2.namedWindow(title)
            try:
                while True:
                    frame = read()
                    row, view = inspect_frame(camera, frame, height, size, args.family)
                    window.append((row, frame.copy()))
                    cv2.imshow(title, view)
                    key = cv2.waitKey(10) & 255
                    if (
                        key in (27, ord("q"), ord("Q"))
                        or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        return
                    if stability([r for r, _ in window])["stable"]:
                        frames = [im for _, im in window]
                        for j, frame in enumerate(frames):
                            path = dest / f"raw_{j + 1:03d}.png"
                            capture.save_png(path, frame)
                            record(frame, path.name)
                        break
            finally:
                cv2.destroyWindow(title)
    else:
        for path in args.images:
            record(cv2.imread(str(path)), str(path.resolve()))
    summary = stability(results)
    core.write_yaml(
        dest / "observations.yaml",
        dict(
            **summary,
            frame="board",
            size_mm=size,
            size_source=source,
            family=args.family,
            height_mm=height,
            rows=results,
        ),
    )
    print(dest, summary)


if __name__ == "__main__":
    main()
