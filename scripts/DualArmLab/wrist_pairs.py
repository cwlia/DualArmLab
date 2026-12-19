# 用途  计算手眼标定静态配对时差，离线核对腕摄 PNG 和从臂位姿。
# 环境  在仓库根目录激活 dualarmlab。视觉组离线回读仅需 NumPy、OpenCV、PyYAML。
# 入口  so101.py wrist-capture --report 调用，也可导入 read_pairs。
# 帮助  python scripts/DualArmLab/so101.py wrist-capture --help
# 示例  python scripts/DualArmLab/so101.py wrist-capture --report ~/dualarmlab-calibration/C01/wrist_run1
# 说明  本模块不连接设备，不做手眼求解。每条 T_base_tool 都使用实测状态对应的工具帧。
"""腕摄配对的时钟、坐标和交接文件约定。"""

import hashlib
import json
import math
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING or __package__:
    from .geometry import BASE, MAX_STATIC_SPREAD_DEG, TOOL, VERSION, numbers, transform
    from .interface import IMAGE_SHAPE
else:
    from geometry import BASE, MAX_STATIC_SPREAD_DEG, TOOL, VERSION, numbers, transform
    from interface import IMAGE_SHAPE

Row = dict[str, Any]
FIT = 20
TOTAL = 25
BATCH_KEYS = (
    "source",
    "calibration_id",
    "camera_id",
    "board_id",
    "arm_id",
    "model_sha256",
    "servo_calibration_sha256",
)
IMAGE_WH = [IMAGE_SHAPE[1], IMAGE_SHAPE[0]]


def sample_info(i: int, planned: int = TOTAL) -> Row:
    """两种入口共用顺序和划分。自选组数仍按原规则保留四分之一。"""
    fit = FIT if planned == TOTAL else planned - planned // 4
    return {
        "sample_id": i,
        "planned": planned,
        "fit_count": fit,
        "split": "fit" if i <= fit else "validation",
        "camera": "wrist",
        "image_wh": IMAGE_WH,
        "pixel_space": "raw",
        "clock": "perf_counter_ns",
    }


def timing(image_ns: int, times: list[int], max_skew_ms: float) -> tuple[int, Row]:
    """从时间上包围新帧的两次反馈中选最近一次，等距优先前一帧。"""
    if not 0 < max_skew_ms <= 100:
        raise ValueError("最大时差应在 (0, 100] ms 内")
    if (
        type(image_ns) is not int
        or len(times) < 3
        or any(type(t) is not int or t <= 0 for t in times)
        or any(a >= b for a, b in pairwise(times))
    ):
        raise ValueError("采样时钟必须是递增的正整数纳秒")
    if min(image_ns - times[0], times[-1] - image_ns) < 50_000_000:
        raise ValueError("没有覆盖图像前后各 50 ms 的状态，画面可能陈旧")
    i = next(j for j, t in enumerate(times) if t >= image_ns)
    before, after = times[i - 1], times[i]
    nearest = i - 1 if image_ns - before <= after - image_ns else i
    delta = (times[nearest] - image_ns) / 1e6
    if abs(delta) > max_skew_ms or after - before > 2 * max_skew_ms * 1e6:
        raise ValueError(f"图像与状态相差 {delta:+.3f} ms 或相邻读数间隔过大")
    return nearest, {
        "t_before_ns": before,
        "t_after_ns": after,
        "t_state_ns": times[nearest],
        "t_image_available_ns": image_ns,
        "delta_ms": delta,
        "max_skew_ms": max_skew_ms,
    }


def j4_only(flags: list[list[str]]) -> bool:
    """至少一次 J4 越界，整个静止窗口没有其他关节越界。"""
    return ["J4"] in flags and all(item in ([], ["J4"]) for item in flags)


def require_formal(row: Row) -> None:
    # 最近读数可能在范围内，但同一窗口的其他读数越界。此时也不允许进入求解。
    if row.get("outside_model") != [] or "window_outside_model" in row or row.get("split") == "diagnostic":
        raise ValueError("关节超出 FK 模型范围或属于诊断样本，请重新选取姿态")


def _check_plan(row: Row, i: int) -> None:
    require_formal(row)
    planned = row.get("planned")
    if type(planned) is not int or i > planned:
        raise ValueError("编号或计划组数不符")
    # 旧清单没有 fit_count。即使当时自选了 25 组，也保留原来的 19 + 6。
    fit = planned - planned // 4
    if "fit_count" in row:
        fit = sample_info(i, planned)["fit_count"]
        if type(row["fit_count"]) is not int or row["fit_count"] != fit:
            raise ValueError("拟合组数与采集计划不符")
    if (
        type(row.get("sample_id")) is not int
        or row.get("sample_id") != i
        or row.get("split") != ("fit" if i <= fit else "validation")
    ):
        raise ValueError("编号或拟合/留出划分不符")


def _check_row(row: Row, folder: Path, i: int | None) -> np.ndarray:
    if i is not None:
        _check_plan(row, i)
    if (
        type(row.get("version")) is not int
        or row.get("version") != VERSION
        or row.get("base_frame") != BASE
        or row.get("tool_frame") != TOOL
        or row.get("length_unit") != "m"
        or row.get("camera") != "wrist"
        or row.get("pixel_space") != "raw"
        or row.get("image_wh") != IMAGE_WH
        or row.get("source") not in ("follower", "synthetic")
        or any(not isinstance(row.get(k), str) or not row[k].strip() for k in BATCH_KEYS)
    ):
        raise ValueError("来源、机位、坐标系或单位不符")
    transform(row.get("T_base_tool"), "T_base_tool")
    state = numbers(row.get("state"), (6,), "从臂状态")
    if np.any(np.abs(state[:5]) > 180) or not 0 <= state[5] <= 100:
        raise ValueError("状态角度或开度无效")
    times = row.get("window_ns")
    stamp = row.get("t_image_available_ns")
    if not isinstance(times, list) or type(stamp) is not int or row.get("clock") != "perf_counter_ns":
        raise ValueError("缺少静止窗口时刻或时钟类型不符")
    bound = float(numbers(row.get("max_skew_ms"), (), "最大时差"))
    nearest, computed = timing(stamp, times, bound)
    if any(row.get(k) != v for k, v in computed.items()):
        raise ValueError("时差或最近状态不符")
    if row["source"] == "follower":
        start = row.get("t_position_read_start_ns")
        raw = row.get("follower_raw")
        if type(start) is not int or not 0 < start <= row["t_state_ns"]:
            raise ValueError("缺少有效的从臂位置读取起始时刻")
        if not isinstance(raw, dict) or any(type(raw.get(f"J{j}")) is not int for j in range(1, 7)):
            raise ValueError("缺少从臂六轴实测刻度")
    spread = numbers(row.get("spread_deg"), (5,), "静止窗口关节变化")
    if np.any(spread < 0) or spread.max() > MAX_STATIC_SPREAD_DEG:
        raise ValueError("采样时从臂未静止")
    window = numbers(row.get("window_state"), (len(times), 6), "窗口状态序列")
    if not np.array_equal(window[nearest], state) or not np.allclose(
        np.ptp(window[:, :5], axis=0), spread, atol=1e-9, rtol=0
    ):
        raise ValueError("最近状态或角度峰峰值与采样窗口不符")
    if i is None:
        flags = row.get("window_outside_model")
        if (
            row.get("split") != "diagnostic"
            or "sample_id" in row
            or folder.name != f"j4_{stamp}"
            or not isinstance(flags, list)
            or len(flags) != len(times)
            or not j4_only(flags)
            or flags[nearest] != row.get("outside_model")
        ):
            raise ValueError("J4 诊断标记与静止窗口不符")
        name = "wrist.png"
    else:
        name = f"wrist_{i:04d}.png"
    if row.get("image_file") != name:
        raise ValueError("图像名不匹配")
    image = (folder / name).read_bytes()
    if not image.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(image).hexdigest() != row.get(
        "image_sha256"
    ):
        raise ValueError(f"{name} 内容与采样时不一致")
    frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_UNCHANGED)
    if frame is None or frame.shape != IMAGE_SHAPE or frame.dtype != np.uint8:
        raise ValueError(f"{name} 图像格式或尺寸不符")
    return frame


def read_diagnostic(folder: Path) -> Row:
    """诊断文件只用于核查，始终与 iter_pairs 的正式清单分开读取。"""
    try:
        row = json.loads((folder / "sample.json").read_text(encoding="utf-8"))
        if not isinstance(row, dict):
            raise ValueError("诊断记录应为一个对象")
        _check_row(row, folder, None)
        return row
    except (OSError, ValueError) as exc:
        raise ValueError(f"{folder.name} 诊断记录无效。{exc}") from exc


def iter_pairs(folder: Path) -> Iterator[tuple[Row, np.ndarray, str]]:
    """逐条返回已核对的配对、同一份 PNG 解码的 BGR 画面和原始清单行摘要。"""
    folder = folder.expanduser()
    if any(folder.glob("P[0-9][0-9]/pair.yaml")):
        raise ValueError("同一目录不能混放 pairs.jsonl 和旧 Pxx/pair.yaml")
    first = previous = None
    with (folder / "pairs.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("每行应为一个配对对象")
                frame = _check_row(row, folder, i)
                if first is None:
                    first = row
                if any(
                    row.get(k) != first.get(k)
                    for k in (
                        *BATCH_KEYS,
                        "planned",
                        "fit_count",
                        "max_skew_ms",
                        "fps",
                        "fourcc",
                        "K_sha256",
                        "board_sha256",
                        "printed_center_distance_mm",
                        "batch_pending",
                    )
                ):
                    raise ValueError("混用不同标定批次、器材或采集参数")
                if previous and row["window_ns"][0] <= previous["window_ns"][-1]:
                    raise ValueError("复用帧或采样时钟回退")
                previous = row
            except (OSError, ValueError) as exc:
                raise ValueError(f"pairs.jsonl 第 {i} 行。{exc}") from exc
            yield row, frame, hashlib.sha256(line.rstrip("\r\n").encode()).hexdigest()
    if first is None:
        raise ValueError("没有已保存的配对")


def read_pairs(folder: Path) -> list[Row]:
    """按清单读取完整配对，不按目录顺序猜测图像和矩阵的对应关系。"""
    return [row for row, _, _ in iter_pairs(folder)]


def report(folder: Path) -> None:
    folder = folder.expanduser()
    diagnostics = sorted((folder / "diagnostics").glob("j4_*"))
    if diagnostics:
        angles = [q[3] for path in diagnostics for q in read_diagnostic(path)["window_state"]]
        print(
            f"J4 诊断 {len(diagnostics)} 组，窗口读数 {min(angles):+.2f}° 至 {max(angles):+.2f}°，"
            "不计入拟合和留出验证"
        )
        if not (folder / "pairs.jsonl").exists():
            raise ValueError("采集不完整，仅有诊断记录，正式配对 0 组")
    rows = read_pairs(folder)
    fit = [r for r in rows if r["split"] == "fit"]
    rotations = np.asarray([r["T_base_tool"] for r in fit])[:, :3, :3]
    singular = np.linalg.svd((rotations - rotations[0]).reshape(-1, 3), compute_uv=False)
    skew = np.abs([r["delta_ms"] for r in rows])
    print(
        f"{rows[0]['source']}  {len(rows)}/{rows[0]['planned']}  拟合 {len(fit)}  留出 {len(rows) - len(fit)}"
    )
    print(f"主机配对绝对时差  中位 {np.median(skew):.3f} ms  最大 {skew.max():.3f} ms")
    print(f"拟合组相对旋转差堆叠矩阵奇异值 {np.round(singular, 5).tolist()}")
    if len(rows) != rows[0]["planned"]:
        raise ValueError("采集不完整，已保存的配对仍可逐条读取")
    if len(fit) < 3 or math.isclose(float(singular[-1]), 0, abs_tol=1e-6):
        print("拟合组姿态不足或旋转退化。请补采绕不平行转轴的姿态。")
    print("仅检查文件与配对。板点可见性、手眼外参和实机精度需独立验证。")
