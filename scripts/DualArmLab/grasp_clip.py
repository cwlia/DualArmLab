"""离线提取单个黑块的抓取候选。保留来源和质检，绝不自动标为合格。"""

import json
import tempfile
from bisect import bisect_left
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

import numpy as np

if __package__:
    from . import joint_ranges, manual_collect as m, s_handoff
    from .interface import action_request
else:
    import joint_ranges
    import manual_collect as m
    import s_handoff
    from interface import action_request


def _local_ranges() -> list[list[int]]:
    """旧日志没有范围快照。只读本机配置，使用前仍需和本次原始反馈逐帧比对。"""
    if __package__:
        from . import devices
    else:
        import devices

    cfg = devices.load_config()
    if not cfg.robot.use_degrees:
        raise ValueError("旧日志需要角度制从臂标定")
    path = devices.calibration_path(devices.one_arm(cfg, "follower"))
    values = json.loads(path.read_text(encoding="utf-8"))
    return joint_ranges.calibration_ranges(values)


def _verified_ranges(motion: dict, evidence: dict) -> list[list[int]]:
    """只信任与整条实测反馈一致的标定。旧日志不声称当前端点就是历史端点。"""
    bounds = motion.get("follower_ranges")
    source = "采集快照"
    if bounds is None:
        source = "本机标定与旧日志交叉核对"
        try:
            bounds = _local_ranges()
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError("存在超 URDF 角度，旧日志缺少可核对的从臂标定") from exc
    joint_ranges.verify_feedback(motion["frames"], bounds)
    evidence["range_source"] = source
    evidence["follower_ranges"] = bounds
    return bounds


def tool_xyz_mm(
    states: Iterable[list[float] | None], *, motion: dict | None = None,
    evidence: dict | None = None, source: str = "state",
) -> np.ndarray:
    """仅供离线复核。超 URDF 时保留实际角度，校验标定和原始帧，不改变控制或规划。"""
    if __package__:
        from .pose import FollowerFK
    else:
        from pose import FollowerFK

    fk = FollowerFK()
    points = []
    outside = {}
    bounds = None
    if motion is not None and evidence is not None and motion.get("follower_ranges") is not None:
        bounds = _verified_ranges(motion, evidence)
    for i, state in enumerate(states):
        row = fk.compute(state) if state is not None else None
        if row is None or (row["outside_model"] and (motion is None or evidence is None)):
            points.append(np.full(3, np.nan))
            continue
        if row["outside_model"] and bounds is None:
            bounds = _verified_ranges(motion, evidence)
        if bounds is not None:
            targets = (motion["frames"][i].get("target_raw") or {}) if source == "action" else {}
            for j, (lo, hi) in enumerate(bounds):
                label = f"J{j + 1}"
                joint_ranges.verify_logged_angle(
                    state[j], lo, hi, label=label, index=i, source=source, target=targets.get(label)
                )
        for label in row["outside_model"]:
            angle = state[int(label[1:]) - 1]
            info = outside.setdefault(label, {"count": 0, "first": i, "max_abs_deg": 0.0})
            info.update(count=info["count"] + 1, last=i, max_abs_deg=max(info["max_abs_deg"], abs(angle)))
        points.append(1000 * np.asarray(row["T_base_tool"])[:3, 3])
    if outside:
        evidence.setdefault("outside_urdf", {})[source] = outside
        evidence["model_sha256"] = fk.model_sha256
    return np.asarray(points).reshape(-1, 3)


# S 宽窗仅用于定位停顿和生成复核片段。正式候选还须通过 s_handoff。
# 用夹持时的工具原点作局部参考，按规划低点距桌 12 mm、方块高 20 mm 换算。
PICK_MM = 12
CUBE_MM = 20
STABLE = 6
S_OPEN_MIN, S_OPEN_MAX = 15, 40
S_GAP_MIN, S_GAP_PREFERRED, S_GAP_MAX = 20, 40, 110
S_XY_MAX = 35
H_HEIGHT_MIN, H_HEIGHT_MAX = 60, 130
LOW_REVIEW_MIN = 40  # 仅供抬升末端复核，不改变实机交接高度。
H_XY_MAX = 30
HOLD_NS = 200_000_000


def jaw_events(values: np.ndarray, sign: int) -> list[int]:
    """60 Hz 请求的持续变化。允许量化平台，回溯到动作起点，排除单点尖峰。"""
    x = sign * values
    result = []
    start = last = None
    for i, step in enumerate(np.diff(x), 1):
        if step < -0.15 or (last is not None and i - last > 4):
            start = last = None
        if step <= 0.1:
            continue
        if start is None:
            start = i
        last = i
        if x[i] - x[start - 1] >= 3 and i + 2 < len(x) and min(x[i + 1 : i + 3]) >= x[i] - 0.3:
            if not result or result[-1] != start:
                result.append(start)
    return result


def _adjusted_at_hover(
    rows: list[m.AlignedRow], xyz: np.ndarray, contact: int, frames: list[dict],
    indices: list[int], jaw: np.ndarray, prev: int, following: int,
) -> bool:
    """仅在高位调小开度后仍自由张爪、重新独立停稳，才分开下一段闭合。"""
    start, end = bisect_left(indices, prev), bisect_left(indices, following)
    if not start or end - start <= STABLE:
        return False
    if not np.all(jaw[prev:following] >= S_OPEN_MIN):
        return False
    # 收窄中可有瞬时疑似接触，但必须未确认、未减压，且随后恢复自由跟随并重新停稳。
    last_suspect = prev
    suspect_count = 0
    for i in range(prev, following):
        frame = frames[i]
        if (
            frame.get("j6_state") not in ("自由跟随", "疑似接触")
            or frame.get("j6_contact_raw") is not None or frame.get("j6_contact_reason")
            or frame.get("j6_relief_raw", 0) != 0
            or frame["state"][5] < S_OPEN_MIN
        ):
            return False
        if frame["j6_state"] == "疑似接触":
            suspect_count += 1
            if suspect_count > STABLE:  # 60 Hz 下只容许约 0.1 秒的未确认瞬态。
                return False
            last_suspect = i
    before = rows[start - 1].state[5]
    for k in range(start, end):
        gap = xyz[k, 2] - xyz[contact, 2] + PICK_MM - CUBE_MM
        if not np.isfinite(gap) or gap < S_GAP_PREFERRED:
            return False
        if k - start < STABLE or indices[k + 1 - STABLE] <= last_suspect:
            continue
        block = slice(k + 1 - STABLE, k + 1)
        delta = xyz[block] - xyz[contact]
        opening = np.array([row.state[5] for row in rows[block]])
        if (
            np.max(delta[:, 2]) + PICK_MM - CUBE_MM <= S_GAP_MAX
            and np.max(np.linalg.norm(delta[:, :2], axis=1)) <= S_XY_MAX
            and np.ptp(delta, axis=0).max() <= 3
            and np.ptp(opening) <= 1
            and np.max(opening) <= min(S_OPEN_MAX, before - 3)
        ):
            return True
    return False


def hover(
    rows: list[m.AlignedRow], xyz: np.ndarray, g: int, contact: int, *, diagnostic: bool = False,
    video: Path | None = None,
) -> int:
    """优先保留原悬停起点，只有低位停顿时仍允许人工复核。"""
    lower = None
    for k in range(g - 1, STABLE - 2, -1):
        block = slice(k + 1 - STABLE, k + 1)
        delta = xyz[block] - xyz[contact]
        gap = delta[:, 2] + PICK_MM - CUBE_MM
        opening = np.array([row.state[5] for row in rows[block]])
        if not (np.ptp(delta, axis=0).max() <= 3 and np.ptp(opening) <= 1):
            continue
        # 诊断只定位接触前最后一个张爪停顿，不可用它替代正式 S。
        if diagnostic:
            matched = np.all(gap > 0) and np.min(opening) >= S_OPEN_MIN
        else:
            matched = (
                np.all((gap >= S_GAP_MIN) & (gap <= S_GAP_MAX))
                and np.max(np.linalg.norm(delta[:, :2], axis=1)) <= S_XY_MAX
                and np.all((S_OPEN_MIN <= opening) & (opening <= S_OPEN_MAX))
            )
        if matched:
            # 平台末尾不能吃掉已经开始的微调或下降。
            while k > 0 and np.linalg.norm(xyz[k] - xyz[k - 1]) > 0.3 and k > block.start:
                k -= 1
            if k == block.start:
                continue
            if np.isfinite(xyz[k:contact]).all() and all(row.state[5] >= S_OPEN_MIN for row in rows[k:g]):
                # 放宽高度不能把原本有效的 S 移到下降中途的第二次停顿。
                if not diagnostic and np.min(gap) < S_GAP_PREFERRED:
                    if lower is None:
                        lower = k
                    continue
                if lower is not None and video is not None:
                    with closing(m.VideoFrames(video / "wrist.mp4")) as reader:
                        image = reader.get(rows[k].wrist_frame)
                        try:
                            black_cube(image)
                        except ValueError:
                            # 两次都看不全时，仍由后续腕摄检查拒绝候选并输出诊断。
                            return lower
                return k
    if lower is not None:
        return lower
    raise ValueError("S 未找到接近前的稳定张爪悬停，请核对开度、位置及停顿")


def _match_handoff(
    rows: list[m.AlignedRow], xyz: np.ndarray, pause: int, g: int, contact: int, evidence: dict, *,
    video: Path | None = None,
) -> int:
    """保留合规停顿。停顿高度不合规时仅搜索相邻、同一次连续下降的交接窗。"""
    delta = xyz[:g] - xyz[contact]
    gap = delta[:, 2] + PICK_MM - CUBE_MM
    xy = np.linalg.norm(delta[:, :2], axis=1)

    def valid(k: int) -> bool:
        # 60 Hz 全区间无接触和高位调爪分隔由 propose 另行核查。
        return s_handoff.accepts(gap[k], xy[k], rows[k].state[5], contact=False)

    if valid(pause):
        return pause
    preferred = (s_handoff.GAP_MIN_MM + s_handoff.GAP_MAX_MM) / 2
    step = -1 if gap[pause] < s_handoff.GAP_MIN_MM else 1
    best = None
    # 低位停顿前可能有更接近交接高度的下降段。未达到标准的窗只供独立复核。
    review_frames = []
    if not s_handoff.GAP_MIN_MM <= gap[pause] <= s_handoff.GAP_MAX_MM:
        for k in range(pause + step, -1 if step < 0 else g, step):
            # 不越过偏离目标、重新抬升或另一次开合。只在通过条件的连续区间中选帧。
            if (
                not np.isfinite(delta[k]).all()
                or xy[k] > s_handoff.XY_MAX_MM
                or step * (gap[k] - gap[k - step]) > 0.3
                or abs(rows[k].state[5] - rows[pause].state[5]) > 1
            ):
                break
            if valid(k):
                if best is None or abs(gap[k] - preferred) < abs(gap[best] - preferred):
                    best = k
            elif best is not None:
                break
            elif (
                step == -1 and max(gap[pause], S_GAP_PREFERRED) < gap[k] < s_handoff.GAP_MIN_MM
                and abs(rows[k].state[5] - s_handoff.DEFAULT_OPENING) <= s_handoff.OPENING_TOLERANCE
            ):
                review_frames.append(k)
    if best is not None:
        evidence["s_descent"] = {"pause": pause, "frame": best}
        return best
    if review_frames and video is not None:
        # VideoFrames 只能顺序读取。同高度取最后一窗，避免纳入更早的横向调整。
        visible = []
        with closing(m.VideoFrames(video / "wrist.mp4")) as reader:
            for k in reversed(review_frames):
                image = reader.get(rows[k].wrist_frame)
                try:
                    black_cube(image, single=True)
                except ValueError:
                    continue
                visible.append(k)
        if visible:
            previous = pause
            pause = max(visible, key=lambda k: (gap[k], k))
            evidence["s_descent_review"] = {"pause": previous, "frame": pause}
    evidence["s_review"] = {
        "gap_mm": float(gap[pause]), "xy_mm": float(xy[pause]), "opening_pct": float(rows[pause].state[5]),
    }
    return pause


def lift(xyz: np.ndarray, contact: int, end: int) -> int:
    """反馈开始持续上升，后续仍须用原片核对方块离桌。"""
    z = xyz[:, 2]
    for k in range(contact + 1, end - 3):
        if z[k] > z[k - 1] + 0.2 and z[k + 3] > z[k - 1] + 2 and min(z[k : k + 4]) >= z[k - 1]:
            return k
    raise ValueError("L 夹持后未检测到持续抬升")


_MOVE_WINDOW = 25
_DEPART_MM = 16
_PROGRESS_MM = 6


def _lift_correction(request: np.ndarray) -> int:
    """仅跳过刚进入交接高度时的短暂侧偏，不向后搜索持稳段。"""
    path = request[: 2 * _MOVE_WINDOW, :2] - request[0, :2]
    distance = np.linalg.norm(path, axis=1)
    departed = np.flatnonzero(distance[:_MOVE_WINDOW] >= _DEPART_MM)
    goal = request[-1, :2] - request[0, :2]
    if not len(departed) or np.linalg.norm(goal) <= H_XY_MAX:
        return 0
    # 越界前以上升为主，随后一个确认窗口内退回边界内至少 3 mm。
    first = int(departed[0])
    rise = request[: first + 1, 2] - request[0, 2]
    back = np.flatnonzero(distance[first : first + _MOVE_WINDOW] <= _DEPART_MM - 3)
    if not len(back) or rise[-1] <= distance[first] or not np.all(rise + 3 >= distance[: first + 1]):
        return 0
    stop = first + int(back[0]) + 1
    progress = path[:stop] @ (goal / np.linalg.norm(goal))
    if distance[:stop].max() > H_XY_MAX or np.ptp(progress) >= _PROGRESS_MM:
        return 0
    # 从侧偏首次越界处重新取方向，保留回摆期间和之后所有原始控制周期。
    return first


def transport(request: np.ndarray, start: int, end: int) -> int:
    """原始请求在抬起后首次持续横移的起点。向前看确认位移，保留第一条请求序号。"""
    xy = request[:, :2]
    if not np.isfinite(xy[start:end]).all():
        raise ValueError("搬运前请求超出运动学模型")
    if end > start:
        start += _lift_correction(request[start:end])
    path = xy[start:end] - xy[start]
    departed = np.flatnonzero(np.linalg.norm(path, axis=1) >= _DEPART_MM)
    if not len(departed):
        raise ValueError("H 无明确搬运位移")
    direction = path[departed[0]] / np.linalg.norm(path[departed[0]])
    for k in range(start + 1, start + int(departed[0]) + 1):
        step = xy[k] - xy[k - 1]
        if step @ direction < 0.01:
            continue
        delta = xy[k : min(end, k + _MOVE_WINDOW)] - xy[k - 1]
        # 忽略抖动及折返。第一次动作可以很小，确认后不能把 H 放在越过阈值的时刻。
        progress = delta @ direction
        if progress[-1] >= _PROGRESS_MM and progress.min() >= -0.5 and progress[:6].max() >= 0.8:
            return k
    raise ValueError("H 未找到独立的横向搬运请求")


def _hold_start(rows: list[m.AlignedRow], lift_frame: int, h: int) -> int:
    start = h
    while start > lift_frame and rows[h].t_obs_ns - rows[start].t_obs_ns < HOLD_NS:
        start -= 1
    return start


def handoff(
    rows: list[m.AlignedRow], xyz: np.ndarray, contact: int, lift_frame: int, h: int, *,
    low_review: bool = False, lateral_review: bool = False,
) -> None:
    """按指定的搬运边界验收。扩大侧移检查范围仅限独立复核分支。"""
    xy_limit = REVIEW_XY_MAX if lateral_review else H_XY_MAX
    if h <= lift_frame or np.linalg.norm(xyz[contact : h + 1, :2] - xyz[contact, :2], axis=1).max() > xy_limit:
        raise ValueError(f"H 抬升至交接前的水平偏移超过 {xy_limit} mm")
    start = _hold_start(rows, lift_frame, h)
    block = xyz[start : h + 1]
    heights = block[:, 2] - xyz[contact, 2] + PICK_MM
    minimum = LOW_REVIEW_MIN if low_review else H_HEIGHT_MIN
    opening = np.array([r.state[5] for r in rows[start : h + 1]])
    if (
        len(block) < STABLE
        or rows[h].t_obs_ns - rows[start].t_obs_ns < HOLD_NS
        or not np.all((minimum <= heights) & (heights <= H_HEIGHT_MAX))
        or np.ptp(block, axis=0).max() > 3
        or not np.all((5 <= opening) & (opening <= 15))
        or np.ptp(opening) > 1
    ):
        raise ValueError(
            f"H 首次横移前未在交接高度持稳 {HOLD_NS / m.NS:.2f} 秒。末段最大单轴变化 "
            f"{np.ptp(block, axis=0).max():.1f} mm（≤3 mm），"
            f"最后估算高度 {heights[-1]:.1f} mm（{minimum}–{H_HEIGHT_MAX} mm）。"
        )


def placement(xyz: np.ndarray, h: int, release: int) -> tuple[int, int]:
    """框口上方下降前的 B 与松开后撤出的 E，最终入框需看主摄。"""
    z = xyz[:, 2]
    for b in range(h + 1, release - 2):
        if z[b] - z[release] > 10 and z[b] - z[b + 1] > 0.2 and z[b] - z[b + 3] > 2:
            if np.linalg.norm(xyz[b, :2] - xyz[h, :2]) >= 8:
                break
    else:
        raise ValueError("B 未找到搬运后向框内下降的起点")
    for e in range(release + 1, len(xyz)):
        if z[e] >= z[release] + 30 and z[e] >= z[b] - 3:
            return b, e
    raise ValueError("E 未检测到松爪后撤离框口")


def _dark_components(image: np.ndarray):
    import cv2

    mask = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 68).astype(np.uint8)
    return sorted(cv2.connectedComponentsWithStats(mask)[2][1:], key=lambda r: -r[4])


def _rotated_square(image: np.ndarray, box: np.ndarray) -> bool:
    """斜放的完整方块在轴对齐外框中的占比可能小于 60%。"""
    import cv2

    x, y, w, h, area = box
    gray = cv2.cvtColor(image[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 68).astype(np.uint8))
    label = 1 + np.argmax(stats[1:, 4])
    if stats[label, 4] != area:
        return False
    points = cv2.findNonZero((labels == label).astype(np.uint8))
    a, b = cv2.minAreaRect(points)[1]
    return min(a, b) > 0 and min(a, b) >= 0.75 * max(a, b) and area >= 0.80 * a * b


def black_cube(image: np.ndarray, *, single: bool = False) -> np.ndarray:
    """当前腕摄、浅色背景、单个黑块的外观筛选。返回中心位置和面积占比。"""
    height, width = image.shape[:2]
    blobs = _dark_components(image)
    if single and len(blobs) > 1 and blobs[1][4] >= 0.025 * width * height:
        raise ValueError("腕摄出现多个显著暗区")
    for box in blobs:
        x, y, w, h, area = box
        if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
            continue
        fraction = area / (height * width)
        if (
            0.025 <= fraction <= 0.35 and 0.55 <= w / h <= 1.65
            and (area / (w * h) >= 0.60 or _rotated_square(image, box))
        ):
            return np.array([(x + w / 2) / width, (y + h / 2) / height, fraction])
    raise ValueError("腕摄未见完整黑块")


def _bottom_cube(image: np.ndarray) -> np.ndarray:
    """仅用于人工复核候选。单块仅下缘出画，仍能定位两侧和上边。"""
    height, width = image.shape[:2]
    blobs = [r for r in _dark_components(image) if r[4] >= 0.025 * width * height]
    if len(blobs) == 1:
        x, y, w, h, area = blobs[0]
        fraction = area / (width * height)
        if (
            0 < x and x + w < width and y >= height * 0.45 and y + h == height
            and 0.60 <= h / w <= 1.6 and 0.03 <= fraction <= 0.25 and area >= 0.60 * w * h
        ):
            return np.array([(x + w / 2) / width, y / height, fraction])
    raise ValueError("S 腕摄未见完整黑块，画面下缘也没有足够的单块轮廓")


def _check_start(reader: m.VideoFrames, rows: list[m.AlignedRow], ev: dict) -> None:
    """优先要求完整目标。下缘部分可见时，另核对起点和最终闭爪前的连续原始帧。"""
    s = ev["S"]
    image = reader.get(rows[s].wrist_frame)
    try:
        black_cube(image, single=True)
        return
    except ValueError:
        first = _bottom_cube(image)
    # 多段收拢仍原样保留最早的 G。末次收拢只作视觉复核，不移动 S 或 G。
    final = ev["last_close_frame"]
    start = final - STABLE
    if s + 2 >= ev["G"] or start <= s + 2 or final > ev["contact_frame"]:
        raise ValueError("S 部分出画，闭爪前没有足够的复核帧")
    for window in (rows[s : s + 3], rows[start:final]):
        if len({r.wrist_frame for r in window}) != len(window):
            raise ValueError("S 部分出画，复核窗内有重复腕摄帧")
    edge = np.stack([first, *(_bottom_cube(reader.get(r.wrist_frame)) for r in rows[s + 1 : s + 3])])
    if np.ptp(edge[:, :2], axis=0).max() > 0.05 or np.ptp(edge[:, 2]) > 0.02:
        raise ValueError("S 下缘目标不稳定")
    # 小面积贴边的起点需额外验证后续可见性，不能靠中间丢失、末尾重新入画的目标通过。
    if first[2] < 0.04:
        for row in rows[s + 3:start]:
            image = reader.get(row.wrist_frame)
            try:
                black_cube(image, single=True)
            except ValueError:
                _bottom_cube(image)
    try:
        track = np.stack([black_cube(reader.get(r.wrist_frame), single=True) for r in rows[start:final]])
    except ValueError as exc:
        raise ValueError("S 部分出画且末次收拢前未连续看清黑块") from exc
    if (
        np.ptp(track[:, :2], axis=0).max() > 0.10 or np.min(track[:, 2]) < 0.06
        or np.max(np.abs(track[:, 0] - 0.5)) > 0.20
    ):
        raise ValueError("S 部分出画，末次收拢前黑块未稳定进入夹持区域")
    ev["partial_start"] = {
        "edge": "bottom", "visible_image_fraction": round(float(first[2]), 4),
        "full_before_close": [start, final - 1],
    }


def _top_cube(image: np.ndarray) -> np.ndarray:
    """夹持后只允许上缘轻度裁切。保留底边、两侧和足够大的一块暗区。"""
    height, width = image.shape[:2]
    blobs = [r for r in _dark_components(image) if r[4] >= 0.025 * width * height]
    if len(blobs) == 1:
        x, y, w, h, area = blobs[0]
        fraction = area / (height * width)
        if (
            y == 0 and 0 < x and x + w < width and h < height
            and 0.70 <= h / w <= 1.5 and 0.06 <= fraction <= 0.35 and area >= 0.60 * w * h
        ):
            return np.array([(x + w / 2) / width, h / 2 / height, fraction])
    raise ValueError("腕摄未见可靠的上缘夹持轮廓")


def check_wrist(reader: m.VideoFrames, rows: list[m.AlignedRow], g: int, h: int) -> dict | None:
    """接触到 H 逐窗检查。上缘出画时，必须能从完整夹持画面连续追踪。"""
    seen = set()
    samples = []
    clipped = []
    for i in range(g, h + 1):
        frame = rows[i].wrist_frame
        image = reader.get(frame)
        try:
            point = black_cube(image, single=True)
        except ValueError:
            if len(seen) < STABLE:
                raise
            point = _top_cube(image)
            clipped.append(i)
        else:
            seen.add(frame)
        samples.append(point)
    track = np.stack(samples)
    x, y, area = np.median(track, axis=0)
    if abs(x - 0.5) > 0.2 or not 0.15 < y < 0.85 or area < 0.06:
        raise ValueError("黑块不在预期夹持区域")
    if np.max(np.abs(track[:, :2] - [x, y])) > 0.10 or np.max(np.abs(track[:, 2] / area - 1)) > 0.30:
        raise ValueError("抬升时黑块在腕摄中的位置或面积不稳定")
    if not clipped:
        return None
    # 即使绝大多数帧被裁切，也要和未出画的抓稳参照比较，不能只和整体中位数比。
    anchor = np.median(track[: clipped[0] - g], axis=0)
    if (
        np.max(np.abs(track[:, :2] - anchor[:2])) > 0.10
        or np.max(np.abs(track[:, 2] / anchor[2] - 1)) > 0.30
        or np.max(np.abs(np.diff(track[:, :2], axis=0))) > 0.05
        or np.max(np.abs(np.diff(track[:, 2]) / anchor[2])) > 0.15
    ):
        raise ValueError("上缘出画期间黑块与夹持参照不连续")
    return {"edge": "top", "first": clipped[0], "last": clipped[-1], "windows": len(clipped)}


def clip_quality(data: dict, s: int, h: int, *, diagnostic: bool = False) -> dict:
    """只按实际入片的原始帧计算帧率，不用导出视频的标称 30 Hz。"""
    qc = m.pick_clip_qc(data, s, h)
    if any(not diagnostic or err["code"] != "fps_low" for err in qc["hard_errors"]):
        raise ValueError(f"片段质检不通过 {qc['hard_errors']} {qc['warnings']}")
    return qc


# 仅在离线复核时显示略有侧偏的轨迹。正式候选和实机仍使用各自的原限值。
REVIEW_XY_MAX = 40


def _delayed_open(frames, jaw, held, first, reference):
    """已离开抓取区时，核验累计松手触发后短暂的量化平台。时间及下发证据缺一不可。"""
    end = held[-1] + 1
    if not 2 <= first - end <= 6 or len(held) < 2:
        return False
    # J6 在最紧请求基础上累计张开 1% 即进入释放跟随。检测器还需要连续张开 3%。
    minimum = np.min(jaw[held[0]:end])
    if not (
        jaw[end - 1] - minimum < 1 <= jaw[end] - minimum
        and np.all(np.diff(jaw[end - 1:first + 1]) >= 0)
        and jaw[first] > jaw[first - 1]
    ):
        return False
    contact = frames[end - 1].get("j6_contact_raw")
    if contact is None or not isinstance(frames[end - 1].get("t_obs_ns"), int):
        return False
    previous = frames[end - 1]["t_obs_ns"]
    for i in range(end, min(first + 60, len(frames))):
        frame = frames[i]
        now = frame.get("t_obs_ns")
        if (
            not isinstance(now, int) or not 0 < now - previous <= 50_000_000
            or frame.get("write_ok") is not True or jaw[i] < jaw[i - 1]
        ):
            return False
        previous = now
        if i <= first:
            if (
                now - frames[end]["t_obs_ns"] > 100_000_000
                or frame.get("j6_state") != "释放跟随" or frame.get("j6_contact_raw") != contact
                or not abs(frame["state"][5] - reference) <= 1
                or not abs(frame["action_sent"][5] - reference) <= 1
            ):
                return False
        elif frame.get("j6_state") not in ("释放跟随", "自由跟随"):
            return False
        elif frame["j6_state"] == "自由跟随" and frame["state"][5] > reference + 2:
            return True
    return False


def _opening_request(frames, jaw, held, opens, evidence, *, at_pick):
    """区分手柄微松与实际放物。跨越释放跟随阶段的推断永远只供复核。"""
    first, end = opens[0], held[-1] + 1
    if frames[end].get("j6_state") != "释放跟随":
        return first
    reference = frames[held[-1]]["state"][5]
    if not 5 <= reference <= 15:
        return first
    # 状态机按累计增量切换；同一次持续张开可能在下个控制周期才跨过量化门槛。
    if first == end + 1 and jaw[end] >= jaw[end - 1] and jaw[first] > jaw[end]:
        evidence["open_threshold_seq"] = first + 1
        return end
    if not at_pick and _delayed_open(frames, jaw, held, first, reference):
        evidence["release_alignment"] = dict(
            follow_seq=end + 1, sustained_seq=first + 1,
            lag_ms=round((frames[first]["t_obs_ns"] - frames[end]["t_obs_ns"]) / 1e6, 3),
        )
        return end
    if not at_pick or first > end or len(opens) < 2:
        return first
    # 手柄仍远小于持物开度，且后面存在独立的实际张开动作。检查中间每条原始反馈。
    for later in opens[1:]:
        if later <= end or not any(
            f.get("j6_state") == "自由跟随" and f["state"][5] > reference + 2
            for f in frames[later:later + 60]
        ):
            continue
        if max(jaw[first:later]) >= reference - 1:
            return first
        if any(
            f.get("j6_state") != "释放跟随" or not f.get("write_ok")
            or abs(f["state"][5] - reference) > 1 or abs(f["action_sent"][5] - reference) > 1
            for f in frames[end:later]
        ):
            return first
        evidence["release_review"] = dict(
            first_open_seq=first + 1, follow_seq=end + 1, later_open_seq=later + 1,
            max_request_pct=round(float(max(jaw[first:later])), 2),
        )
        return later
    return first


def _lift_pause(rows, xyz, request, indices, contact, lift_frame, release):
    """只考虑抓取区域内第一次稳定反馈。已经平移搬运、下降或离区后不能再找 H。"""
    origin = xyz[contact]
    raw_contact = indices[contact]
    goal = request[release - 1, :2] - request[raw_contact, :2]
    travel = np.linalg.norm(goal)
    if not np.isfinite(travel) or travel <= REVIEW_XY_MAX:
        return None
    direction = goal / travel
    limit = bisect_left(indices, release)
    highest = -np.inf
    for i in range(lift_frame, limit):
        delta = xyz[i] - origin
        height = delta[2] + PICK_MM
        highest = max(highest, height)
        if (
            not np.isfinite(delta).all() or np.linalg.norm(delta[:2]) > REVIEW_XY_MAX
            or delta[:2] @ direction >= _DEPART_MM * 2
            or height > H_HEIGHT_MAX + 3 or highest - height > 5
        ):
            return None
        j = _hold_start(rows, lift_frame, i)
        if rows[i].t_obs_ns - rows[j].t_obs_ns < HOLD_NS:
            continue
        if np.ptp(xyz[j:i + 1], axis=0).max() > 3:
            continue
        if not H_HEIGHT_MIN <= height <= H_HEIGHT_MAX:
            return None
        # 先平移再停顿不能伪装成抬升调姿。检查每个原始请求，不能只看 30 Hz 的抽样点。
        path = request[raw_contact:indices[i] + 1] - request[raw_contact]
        if not np.isfinite(path).all() or np.linalg.norm(path[:, :2], axis=1).max() > 2 * H_XY_MAX:
            return None
        forward = path[:, :2] @ direction
        if forward.max() >= 2 * _DEPART_MM:
            return None
        # 包括慢速等高搬运。不能仅凭在新位置停了足够长时间就重置基准。
        left = 0
        for k in range(len(path)):
            while np.ptp(path[left:k + 1, 2]) > 3:
                left += 1
            if forward[k] - np.min(forward[left:k + 1]) >= _DEPART_MM:
                return None
        for k in np.flatnonzero(forward >= _DEPART_MM):
            prev = max(0, k - _MOVE_WINDOW)
            if forward[k] - forward[prev] >= _DEPART_MM and path[k, 2] - path[prev, 2] < _PROGRESS_MM:
                return None
        # 留下第一次停稳的位置，不跨越中途停顿去找更晚的停稳点。
        return i
    return None


def _handoff_at(rows, xyz, request, indices, contact, lift_frame, move, evidence, *, low=False, review=False):
    h = bisect_left(indices, move) - 1
    evidence.update(transport_seq=move + 1, last_before_transport=h)
    if h <= lift_frame:
        raise ValueError("H 在抬升之前已检测到横移请求")
    start = _hold_start(rows, lift_frame, h)
    peak = np.linalg.norm(xyz[contact:h + 1, :2] - xyz[contact, :2], axis=1).max()
    evidence["before_transport"] = {
        "height_mm": round(float(xyz[h, 2] - xyz[contact, 2] + PICK_MM), 2),
        "spread_mm": np.ptp(xyz[start:h + 1], axis=0).round(2).tolist(),
        "max_xy_mm": round(float(peak), 2),
    }
    handoff(rows, xyz, contact, lift_frame, h, low_review=low, lateral_review=review)
    request_start = indices[start if low else h - STABLE + 1]
    if np.ptp(request[request_start:move], axis=0).max() > 3:
        raise ValueError("H 反馈稳定但交接前动作请求仍在移动")
    if review and peak > H_XY_MAX:
        evidence["lateral_review"] = round(float(peak), 2)
    return h, start


def propose(data: dict, evidence: dict, reasons: list[str], *, video: Path | None = None) -> dict[str, int]:
    """60 Hz 定位请求，30 Hz 定位反馈。绝不把第一条搬运动作带入 H。"""
    rows, frames = data["rows"], data["motion"]["frames"]
    indices = [r.control_index for r in rows]
    held = [i for i, f in enumerate(frames) if f.get("j6_state") == "夹持保持"]
    if not held:
        raise ValueError("未进入 J6 夹持保持")
    if held[-1] - held[0] + 1 != len(held):
        raise ValueError("多次夹持或夹持中断，请单次重录")
    contact = bisect_left(indices, held[0])
    end = bisect_left(indices, held[-1] + 1)
    if not 0 < contact < end < len(rows):
        raise ValueError("缺少夹持前或松爪后的对齐记录")
    evidence["contact_frame"] = contact
    xyz = tool_xyz_mm((row.state for row in rows), motion=data["motion"], evidence=evidence)
    if not np.isfinite(xyz[contact:end]).all():
        raise ValueError("夹持期间缺少有效模型位姿")
    jaw = np.array([f["action"][5] for f in frames], dtype=float)
    closes = [i for i in jaw_events(jaw, -1) if i <= held[0]]
    opening_events = jaw_events(jaw, 1)
    opens = [i for i in opening_events if i > held[0]]
    if not closes or not opens:
        raise ValueError("未找到持续闭爪和松爪请求")
    # 区外调爪沿用原有分隔。区内只有独立的张爪停顿能分开两次请求。
    # 使用夹持时的工具原点做参考，与 S 的估算高度一致；未知位姿不视为高位。
    high_adjustments = [
        i for i in closes
        if xyz[bisect_left(indices, i), 2] - xyz[contact, 2] + PICK_MM - CUBE_MM > S_GAP_MAX
    ]
    if high_adjustments:
        evidence["high_adjustment_frames"] = [bisect_left(indices, i) for i in high_adjustments]
        if closes[-1] == high_adjustments[-1]:
            raise ValueError("夹持前只找到高位调爪，未找到接近方块后的闭爪请求")
    g_raw = closes[-1]
    for prev in reversed(closes[:-1]):
        if high_adjustments and prev == high_adjustments[-1]:
            break
        if any(prev < i < g_raw for i in opening_events):
            break
        if _adjusted_at_hover(rows, xyz, contact, frames, indices, jaw, prev, g_raw):
            high_adjustments.append(prev)
            evidence["high_adjustment_frames"] = [bisect_left(indices, i) for i in high_adjustments]
            evidence["hover_adjustment_seq"] = prev + 1
            break
        g_raw = prev
    previous = [
        bisect_left(indices, i) for i in closes if i < g_raw and jaw[i - 1] >= S_OPEN_MIN
        and xyz[bisect_left(indices, i), 2] <= xyz[contact, 2] + 24
    ]
    if previous:
        evidence["previous_close_frames"] = previous
        reasons.append("同一条中有更早的低位闭爪，疑似补抓，请单次重录")
    # 只复查尚在抓取区的提早释放，不改动正常到框松爪。
    edge = xyz[end - 1] - xyz[contact]
    at_pick = np.linalg.norm(edge[:2]) <= H_XY_MAX
    release = _opening_request(frames, jaw, held, opens, evidence, at_pick=at_pick)
    if evidence.get("release_review"):
        end = bisect_left(indices, release)
    g, r = bisect_left(indices, g_raw), bisect_left(indices, release)
    evidence["last_close_frame"] = bisect_left(indices, closes[-1])
    evidence.update(G=g, R=r, close_seq=g_raw + 1, release_seq=release + 1)
    early_loss = release > held[-1] + 1 and "release_review" not in evidence
    if not 0 < g <= contact < r < len(rows) or early_loss:
        raise ValueError("闭爪、夹持和松爪请求顺序异常或提前失去夹持")
    try:
        pause = hover(rows, xyz, g, contact, video=video)
        s = _match_handoff(rows, xyz, pause, g, contact, evidence, video=video)
        if high_adjustments and indices[min(s, pause)] <= high_adjustments[-1]:
            raise ValueError("高位调爪后缺少独立悬停，请复核 S")
        if any(f.get("j6_state") != "自由跟随" for f in frames[indices[min(s, pause)] : g_raw]):
            raise ValueError("S 至闭爪前已有接触或夹持异常，请人工复核")
        evidence["S"] = s
        evidence["opening_pct"] = round(float(rows[s].state[5]), 2)
        evidence["offset_mm"] = round(float(np.linalg.norm(xyz[s, :2] - xyz[contact, :2])), 2)
        evidence["preclose_max_pct"] = round(float(max(r.state[5] for r in rows[s:g])), 2)
        evidence["estimated_gap_mm"] = round(float(xyz[s, 2] - xyz[contact, 2] + PICK_MM - CUBE_MM), 2)
    except ValueError as exc:
        try:
            pause = hover(rows, xyz, g, contact, diagnostic=True)
        except ValueError:
            reasons.append(str(exc))
        else:
            gap = float(xyz[pause, 2] - xyz[contact, 2] + PICK_MM - CUBE_MM)
            offset = float(np.linalg.norm(xyz[pause, :2] - xyz[contact, :2]))
            opening = rows[pause].state[5]
            evidence["approach_pause"] = dict(
                frame=pause, gap_mm=round(gap, 2), offset_mm=round(offset, 2), opening_pct=round(opening, 2)
            )
            reasons.append(
                f"S 未通过。第 {pause} 窗停顿时开度 {opening:.1f}%（候选 {S_OPEN_MIN}–{S_OPEN_MAX}%），"
                f"估算距块顶 {gap:.1f} mm（{S_GAP_MIN}–{S_GAP_MAX} mm），水平偏差 {offset:.1f} mm（≤{S_XY_MAX} mm）。"
            )
    lift_frame = lift(xyz, contact, min(end, r))
    evidence["L"] = lift_frame
    # 如果离开抬升区域后才达到标准高度，从高处反查会漏掉已经发生的搬运。
    # 只在这种情况下从夹持开始反查首条横移，不在移动中寻找更晚的停顿。
    heights = xyz[lift_frame:r, 2] - xyz[contact, 2] + PICK_MM
    high = np.flatnonzero(heights >= H_HEIGHT_MIN)
    outside = np.flatnonzero(np.linalg.norm(xyz[lift_frame:r, :2] - xyz[contact, :2], axis=1) > H_XY_MAX)
    low_review = bool(len(outside) and (not len(high) or outside[0] < high[0]))
    if not low_review and not len(high):
        raise ValueError("H 抬升不足交接高度")
    anchor = indices[contact] if low_review else indices[lift_frame + int(high[0])] - 1
    # 此处用日志 action（保护前的关节请求），不能用 action_sent 或画面开始移动的时刻。
    request = tool_xyz_mm(
        (f["action"] for f in frames), motion=data["motion"], evidence=evidence, source="action"
    )
    args = rows, xyz, request, indices, contact, lift_frame
    try:
        move = transport(request, anchor, release)
        h, start = _handoff_at(*args, move, evidence, low=low_review)
    except ValueError as original:
        pause = _lift_pause(*args, release)
        if pause is None:
            raise
        # 在停稳段起点重建位移基准，仍按首条搬运请求的前一窗截断。
        retry = {}
        try:
            move = transport(request, indices[pause], release)
            h, start = _handoff_at(*args, move, retry, review=True)
        except ValueError:
            raise original from None
        if low_review and not retry.get("lateral_review"):
            raise
        low_review = False
        evidence["lift_adjustment"] = dict(
            first_check=evidence.get("last_before_transport"), cause=str(original), stable_window=pause,
        )
        evidence.update(retry)
    if any(abs(f["state"][5] - frames[held[0]]["state"][5]) > 2 for f in frames[held[0] : move]):
        raise ValueError("夹持期间开度突变")
    if low_review:
        evidence["low_handoff"] = {
            "min_height_mm": LOW_REVIEW_MIN, "standard_min_mm": H_HEIGHT_MIN,
            "hold_start": start, "first_outside": lift_frame + int(outside[0]),
        }
    evidence["H"] = h
    evidence["estimated_height_mm"] = round(float(xyz[h, 2] - xyz[contact, 2] + PICK_MM), 2)
    b, e = placement(xyz, h, r)
    evidence.update(B=b, E=e)
    if "S" not in evidence:
        return {}
    return m.parse_stage_text(",".join(str(evidence[k]) for k in m.PICK_STAGE_KEYS), len(rows))


def validate_record(video: Path, motion: dict) -> None:
    if motion["video_id"] != video.name or motion["release_verified"] is not True:
        raise ValueError("同次录像编号或停机卸力复核缺失")
    if motion["stop_reason"] != "KeyboardInterrupt":
        raise ValueError(f"非手动停止，需复核 {motion['stop_reason']}")
    _validate_sent_frames(motion["frames"])


def _validate_sent_frames(frames: list[dict]) -> None:
    zero = {f"J{k}": 0 for k in range(1, 7)}
    for seq, frame in enumerate(frames, 1):
        if frame.get("status") != zero or frame.get("j6_status", 0) != 0:
            raise ValueError("原始记录有关节报警或状态缺失")
        if (
            frame.get("seq") != seq
            or frame.get("write_ok") is not True
            or type(frame.get("t_write_ns")) is not int
            or frame["t_write_ns"] < frame["t_obs_ns"]
        ):
            raise ValueError(f"控制周期 {seq} 缺少可核对的发送记录")
        for field in ("state", "action", "action_sent"):
            values = m._six(frame.get(field))
            if values is None:
                raise ValueError(f"控制周期 {seq} 缺少 {field}")
            action_request(values)


def return_stop_frame(motion: dict) -> int | None:
    """仅识别同次日志中明确未写入的末周期 J2 端点保护。撤离顺序另由阶段检测验证。"""
    frames = motion.get("frames", [])
    if (
        len(frames) < 2 or not motion.get("video_id") or motion.get("release_verified") is not True
        or motion.get("stop_after_frame") is not True or motion.get("stop_frames") != len(frames)
        or motion.get("stop_dropped") != 0 or motion.get("invalid") or motion.get("sequence_error")
        or motion.get("dropped") or motion.get("ignored_tail_seq") is not None
    ):
        return None
    last = frames[-1]
    requested = last.get("requested_raw")
    target = requested.get("J2") if isinstance(requested, dict) else None
    bounds = motion.get("follower_ranges")
    if type(target) is not int or not bounds:
        return None
    lo, hi = bounds[1]
    if (
        motion.get("stop_reason") != f"ValueError J2 目标 {target}，端点偏差过大或读数跳变，停止跟随"
        or joint_ranges.in_count_range(target, lo, hi)
        or last.get("seq") != len(frames) or last.get("phase") != "following"
        or last.get("action_source") != "teleoperate" or last.get("write_ok") is not False
        or last.get("write_attempted", False) is not False
        or {"t_write_ns", "write_ms", "action_sent", "action", "command_raw"}.intersection(last)
        or last.get("status") != {f"J{k}": 0 for k in range(1, 7)} or last.get("j6_status", 0) != 0
        or any(f.get("write_ok") is not True for f in frames[:-1])
    ):
        return None
    return len(frames)


def _return_lag(motion: dict) -> dict | None:
    """用采集快照解释短时端点保持为何不可用，不把目标当成已发指令。"""
    prev, last = motion["frames"][-2:]
    sent = (prev.get("command_raw") or {}).get("J2")
    feedback = (last.get("follower_raw") or {}).get("J2")
    if type(sent) is not int or type(feedback) is not int:
        return None
    return dict(previous_sent=sent, feedback=feedback, requested=last["requested_raw"]["J2"],
                lag=abs(sent - feedback), lag_limit=joint_ranges.EDGE_LAG_COUNTS)


def _review_return(video: Path, data: dict, report: dict, seq: int) -> None:
    """在完整质检之外复核保护前的 S–H。绝不改写 stop、正式 stages 或训练准入。"""
    motion = data["motion"]
    if motion["video_id"] != video.name:
        raise ValueError("回程保护日志与录像编号不一致")
    frames = motion["frames"][:-1]
    _validate_sent_frames(frames)
    # 原有 30 Hz 窗号和双摄索引保持不变。仅移除选中了未发送末帧的尾窗。
    rows = data["rows"]
    if rows and rows[-1].control_index == len(frames):
        rows = rows[:-1]
    if not rows or any(r.control_index is None or r.control_index >= len(frames) for r in rows):
        raise ValueError("回程保护前存在控制空窗")
    prefix = dict(data, rows=rows, motion=dict(motion, frames=frames))
    qc = m.qc_episode(**prefix)
    if any(item["code"] not in ("fps_low", "view_coverage") for item in qc["hard_errors"]):
        raise ValueError("回程保护前另有数据异常，请复核原始记录")
    ev, problems = report["evidence"], []
    stages = propose(prefix, ev, problems, video=video)
    if problems or not stages:
        raise ValueError(" / ".join(problems) or "保护前未识别完整取放")
    if not (stages["H"] < stages["R"] < stages["E"] < len(rows) - 1):
        raise ValueError("保护前未确认松爪并撤离")
    errors, warnings = m._stage_qc_issues(rows, stages, len(rows))
    if errors:
        raise ValueError(f"回程保护前的关键帧质检未通过 {errors}")
    s, h = stages["S"], stages["H"]
    quality = clip_quality(prefix, s, h)
    report["return_stop"] = {
        "seq": seq, "reason": motion["stop_reason"], "withdraw_frame": stages["E"],
        "release_verified": True, "stage_warnings": warnings,
    }
    report["quality"] = quality
    with closing(m.VideoFrames(video / "wrist.mp4")) as reader:
        try:
            black_cube(reader.get(rows[s].wrist_frame))
        except ValueError as exc:
            raise ValueError(f"S {exc}") from exc
        partial = check_wrist(reader, rows, ev["contact_frame"], h)
        if partial:
            ev["partial_hold"] = partial
    report["review_segment"] = {
        "start": s, "end": h, "frames": h - s + 1, "video": "preview.mp4", "stages": stages,
    }
    report["status"] = "保护前片段待复核，整条不合格"
    report["review_notes"] = ["仅供独立复核。回程保护记录和全片质检保留，不能直接采纳或训练。"]
    if partial:
        report["review_notes"].append("夹持时黑块上缘出画，请人工核对有无滑落。")


def analyze(video: Path, data: dict) -> dict:
    qc = m.qc_episode(**data)
    reasons = [err["detail"] for err in qc["hard_errors"]]
    evidence = {}
    report = {
        "task": m.PICK_TASK,
        "candidate_limits": {
            "s_open_pct": [
                s_handoff.DEFAULT_OPENING - s_handoff.OPENING_TOLERANCE,
                s_handoff.DEFAULT_OPENING + s_handoff.OPENING_TOLERANCE,
            ],
            "s_gap_mm": [s_handoff.GAP_MIN_MM, s_handoff.GAP_MAX_MM],
            "s_xy_max_mm": s_handoff.XY_MAX_MM,
            "pause_search": dict(open_pct=[S_OPEN_MIN, S_OPEN_MAX], gap_mm=[S_GAP_MIN, S_GAP_MAX],
                                 preferred_gap_mm=S_GAP_PREFERRED, xy_max_mm=S_XY_MAX),
            "h_height_mm": [H_HEIGHT_MIN, H_HEIGHT_MAX], "low_review_min_mm": LOW_REVIEW_MIN,
            "h_xy_max_mm": H_XY_MAX, "review_xy_max_mm": REVIEW_XY_MAX, "hold_ns": HOLD_NS,
        },
        "status": "未生成候选",
        "full_session": qc,
        "evidence": evidence,
        "reasons": reasons,
        "geometry": "按工具原点相对夹持位移、规划夹持高度 12 mm 估算。须对照实际 S 和持物高度复核。",
    }
    if (seq := return_stop_frame(data["motion"])) is not None:
        reasons.append(data["motion"]["stop_reason"])
        if lag := _return_lag(data["motion"]):
            evidence["j2_return"] = lag
            if lag["lag"] > lag["lag_limit"]:
                reasons.append(
                    f"J2 已发目标 {lag['previous_sent']} 与反馈 {lag['feedback']} 差 {lag['lag']} 刻度，"
                    f"超过端点保持允许的 {lag['lag_limit']}。末次请求 {lag['requested']} 未发送。"
                )
        try:
            _review_return(video, data, report, seq)
        except ValueError as exc:
            reasons.append(str(exc))
        return report
    # 首尾覆盖不足仍阻止候选。继续查 S/H，使试录可以单独回看中段。
    if any(err["code"] not in ("fps_low", "view_coverage") for err in qc["hard_errors"]):
        return report
    try:
        if not any(err["code"] == "view_coverage" for err in qc["hard_errors"]):
            reasons.clear()  # 全程低帧率保留在 full_session，另查 S–H。
        validate_record(video, data["motion"])
        stages = propose(data, evidence, reasons, video=video)
        if not stages:
            return report
        rows = data["rows"]
        # 即使全片帧率低也须检查关键帧，避免把缺图或严重不同步误归为单一帧率问题。
        report["full_session"] = m.qc_episode(**data, stages=stages)
        for err in report["full_session"]["hard_errors"]:
            if err["code"] != "fps_low" and err["detail"] not in reasons:
                reasons.append(err["detail"])
        if reasons:
            return report
        s, h = stages["S"], stages["H"]
        report["quality"] = m.pick_clip_qc(data, s, h)
        if errors := report["quality"]["hard_errors"]:
            reasons.extend(err["detail"] for err in errors)
            return report
        with closing(m.VideoFrames(video / "wrist.mp4")) as reader:
            _check_start(reader, rows, evidence)
            partial_hold = check_wrist(reader, rows, evidence["contact_frame"], h)
        notes = [e["detail"] + "。仅 S–H 通过帧率检查，完整取放未通过。"
                 for e in report["full_session"]["hard_errors"]]
        if "hover_adjustment_seq" in evidence:
            notes.append(f"第 {evidence['hover_adjustment_seq']} 个控制周期为高位调爪，随后重新停稳。请复核实际闭爪起点。")
        if partial_hold:
            evidence["partial_hold"] = partial_hold
            notes.append(f"夹持中有 {partial_hold['windows']} 窗黑块上缘出画，轮廓连续。请人工核对是否滑落。")
        if partial := evidence.get("partial_start"):
            lo, hi = partial["full_before_close"]
            notes.append(f"S 黑块下缘出画，第 {lo}–{hi} 窗在末次收拢前完整可见。请核对接近过程和首次收拢。")
        if evidence["estimated_gap_mm"] < S_GAP_PREFERRED:
            notes.append("低位悬停，请对照实机接手高度和腕摄视野。")
        if evidence["preclose_max_pct"] - evidence["opening_pct"] > 2:
            notes.append("S 后继续张爪，请核对起始开度和闭爪请求。")
        if descent := evidence.get("s_descent"):
            notes.append(
                f"原停顿第 {descent['pause']} 窗不符合接手高度，改用相邻下降第 {s} 窗。请核对腕摄及接近速度。"
            )
        if earlier := evidence.get("s_descent_review"):
            notes.append(
                f"低位停顿在第 {earlier['pause']} 窗，前移至同次接近中腕摄可见的第 {s} 窗。"
                "估算高度仍不足，仅供复核。"
            )
        if not 76 <= evidence["estimated_height_mm"] <= 125:
            notes.append("H 高度估算超出实机交接范围，需核对持物高度。")
        report["review_notes"] = notes
        if "open_threshold_seq" in evidence:
            notes.append("松爪请求与释放跟随相差一个控制周期，已回溯至进入释放跟随的时刻。")
        if "lift_adjustment" in evidence:
            notes.append("抬升含调姿，已按抓取区内首次停稳及其后的首条搬运请求复算 H。请复核是否已提前搬运。")
        if review := evidence.get("s_review"):
            limits = report["candidate_limits"]
            notes.append(
                f"S 开度 {review['opening_pct']:.2f}%、距块顶 {review['gap_mm']:.2f} mm、"
                f"水平偏差 {review['xy_mm']:.2f} mm。程序要求开度 {limits['s_open_pct']}%、"
                f"距块顶 {limits['s_gap_mm']} mm、水平偏差 ≤{limits['s_xy_max_mm']:g} mm。"
            )
        if aligned := evidence.get("release_alignment"):
            notes.append(
                f"第 {aligned['follow_seq']} 周期进入释放跟随，{aligned['lag_ms']} ms 后识别出持续张爪。"
                "按释放跟随起点复核，请确认入框与松爪顺序。"
            )
        if aligned or evidence.get("release_review") or evidence.get("lateral_review") or review:
            if evidence.get("release_review"):
                notes.append("提前进入释放跟随，反馈和腕摄仍显示持物。仅供复核，不能自动采纳。")
            if evidence.get("lateral_review"):
                notes.append(f"抬升侧偏 {evidence['lateral_review']} mm，超过正式候选范围，仅供复核。")
            report["status"] = "抓取边界，独立复核"
            reasons.append("S 未通过程序接手条件，仅供复核" if review else "非标准交接，未生成可采纳阶段")
            report["review_segment"] = dict(
                kind="hold_review", start=s, end=h, frames=h - s + 1, video="preview.mp4", stages=stages
            )
        elif evidence.get("low_handoff"):
            notes.append("仅供低位抬稳复核。不能直接采纳、训练或作为实机交接高度。")
            report["status"] = "低位抬稳，独立复核"
            report["reasons"].append("H 低于常规候选高度，仅供独立复核")
            report["review_segment"] = dict(
                kind="low_handoff", start=s, end=h, frames=h - s + 1, video="preview.mp4", stages=stages
            )
        else:
            report.update(stages=stages, frames=h - s + 1, status="候选，待人工复核")
    except ValueError as exc:
        reasons.append(str(exc))
    return report


def pilot_diagnostic(video: Path, data: dict, report: dict) -> dict | None:
    """仅试录可回看不合格的动作段。非标准边界不写入 stages，不导出控制数据。"""
    ev = report["evidence"]
    start = ev.get("S", ev.get("approach_pause", {}).get("frame"))
    end = ev.get("last_before_transport")
    errors = report.get("quality", report["full_session"])["hard_errors"]
    fps_only = (
        "S" in ev and "H" in ev and bool(errors)
        and all(err["code"] == "fps_low" for err in errors)
        and report["reasons"] == [err.get("detail") for err in errors]
    )
    if (
        report.get("stages") or report.get("review_segment")
        or (not report.get("return_stop") and any(
            err["code"] not in ("fps_low", "view_coverage") for err in report["full_session"]["hard_errors"]
        ))
        or "previous_close_frames" in ev or start is None or end is None
        or not (0 <= start < ev["G"] <= ev["contact_frame"] < ev["L"] < end < ev["R"])
        or (not fps_only and not any(reason.startswith(("S ", "H ")) for reason in report["reasons"]))
    ):
        return None
    rows = data["rows"]
    try:
        quality = clip_quality(data, start, end, diagnostic=True)
        for item in quality.get("hard_errors", []):
            if item["detail"] not in report["reasons"]:
                report["reasons"].append("仅供回看，片段" + item["detail"])
        with closing(m.VideoFrames(video / "wrist.mp4")) as reader:
            # 诊断片保留起始画面，便于排查目标出框。
            for i in range(start, ev["G"]):
                image = reader.get(rows[i].wrist_frame)
                try:
                    black_cube(image)
                except ValueError:
                    continue
                break
            else:
                raise ValueError("闭爪前腕摄始终未见完整黑块")
            if i != start:
                report["reasons"].append(f"腕摄在第 {start} 窗未识别到完整黑块，首次完整识别在第 {i} 窗")
            partial = check_wrist(reader, rows, ev["contact_frame"], end)
            if partial:
                ev["partial_hold"] = partial
                report["reasons"].append("夹持时黑块上缘出画，诊断片仅供人工回看")
        report["diagnostic_quality"] = quality
    except ValueError as exc:
        report["reasons"].append(str(exc))
        return None
    return {"start": start, "end": end, "frames": end - start + 1, "video": "diagnostic.mp4"}


def write_clip(
    folder: Path, video: Path, data: dict, clip: dict, *, diagnostic: bool = False, review: bool = False,
) -> None:
    import av
    import cv2

    if diagnostic:
        rows = data["rows"][clip["start"] : clip["end"] + 1]
    else:
        rows = data["rows"][clip["S"] : clip["H"] + 1]
        m._write_alignment_csv(folder / "alignment.csv", rows, data["motion"])
        m._write_control_jsonl(folder / "control.jsonl", video.name, rows, data["motion"])
    with (
        closing(m.VideoFrames(video / "top.mp4")) as top,
        closing(m.VideoFrames(video / "wrist.mp4")) as wrist,
        av.open(str(folder / ("diagnostic.mp4" if diagnostic else "preview.mp4")), "w") as preview,
    ):
        stream = preview.add_stream("libx264", rate=m.FPS)
        stream.width, stream.height, stream.pix_fmt = 1280, 480, "yuv420p"
        for row in rows:
            a, b = top.get(row.top_frame), wrist.get(row.wrist_frame)
            pair = np.hstack([a, b])
            stage = "S   Approach" if row.frame_index < clip["G"] else "G   Grip / lift"
            if row.frame_index >= clip["L"]:
                stage = "L   Lift"
            if diagnostic:
                stage = "REVIEW ONLY  |  " + stage[4:]
            elif row.frame_index == clip["H"]:
                stage = "H   Handoff"
            if review:
                stage = "REVIEW ONLY  |  " + stage
            elapsed = (row.t_obs_ns - data["rows"][0].t_obs_ns) / m.NS
            label = f"{stage:<16}  {elapsed:.2f} s   #{row.frame_index}"
            cv2.rectangle(pair, (0, 0), (595, 38), (18, 28, 42), -1)
            cv2.putText(pair, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pair, format="rgb24")):
                preview.mux(packet)
        for packet in stream.encode():
            preview.mux(packet)

def extract(video: Path, log: Path, output: Path, *, session: dict | None = None) -> dict:
    """只发布复核材料，正式数据和训练标签统一交给 record export --pick-only。"""
    if output.exists() or output.is_symlink() or output.is_relative_to(video):
        raise ValueError("请使用原片目录之外尚不存在的输出目录")
    hashes = m._source_hashes(video, log)
    if session is not None and session.get("source_sha256") != hashes:
        raise ValueError("原片或日志与登记时不一致")
    legacy = session is not None and "alignment_mode" not in session
    data = m.compute_episode(video, log, legacy=legacy)
    if session is not None and len(data["rows"]) != session["total_frames"]:
        raise ValueError("重新对齐的帧数与登记不一致")
    report = analyze(video, data)
    report.update(
        video_dir=str(video), motion_log=str(log), source_sha256=hashes,
        alignment_mode="first" if legacy else "causal_pair_v2",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "result"
        dest.mkdir()
        if stages := report.get("stages"):
            write_clip(dest, video, data, stages)
        elif segment := report.get("review_segment"):
            write_clip(dest, video, data, segment["stages"], review=True)
        elif (session and session["split"] == "pilot") or (session is None and report.get("return_stop")):
            if diagnostic := pilot_diagnostic(video, data, report):
                report["diagnostic"] = diagnostic
                ev = report["evidence"]
                write_clip(dest, video, data, dict(diagnostic, G=ev["G"], L=ev["L"]), diagnostic=True)
        if m._source_hashes(video, log) != hashes:
            raise ValueError("导出时原片或日志发生变化")
        (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        dest.rename(output)
    print(f"{report['status']}，详情见 {output / 'report.json'}")
    for reason in report["reasons"]:
        print(f"  ! {reason}")
    for note in report.get("review_notes", []):
        print(f"  复核提示  {note}")
    if outside := report["evidence"].get("outside_urdf"):
        labels = sorted(set().union(*(set(joints) for joints in outside.values())))
        print("  " + "、".join(labels) + " 超出 URDF，已按从臂标定核对，位姿仅供离线估算。")
    if segment := report.get("review_segment"):
        label = {"low_handoff": "低位抬稳片段", "hold_review": "抓取复核片段"}.get(
            segment.get("kind"), "回程保护前片段"
        )
        print(f"  {label} {segment['start']}–{segment['end']}，仅供复核 {output / 'preview.mp4'}")
    if report.get("diagnostic"):
        print(f"  试录诊断视频（无正式 S–H 标签） {output / 'diagnostic.mp4'}")
    if stages:
        print(f"  {stages}，双摄预览 {output / 'preview.mp4'}")
    return report
