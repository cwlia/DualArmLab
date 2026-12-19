# 用途  给手眼标定采集原始腕摄 PNG 和同一静止窗口内的从臂末端位姿。
# 环境  仓库根目录，conda activate dualarmlab。需 kinematics、OpenCV 和从臂校准。
# 入口  通过 so101.py wrist-capture 调用，配置沿用 configs/DualArmLab/so101.yaml。
# 帮助  python scripts/DualArmLab/so101.py wrist-capture --help
# 示例  python scripts/DualArmLab/so101.py wrist-capture --round 1 --session W01
# 说明  仅打开腕摄和已卸力的从臂。支撑从臂，静止后按回车，Esc 结束。无窗口用 --no-preview。
"""静态手眼标定配对。不启动力矩，不写关节目标，不调用遥操或主摄。"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from lerobot.cameras.opencv import OpenCVCamera

if TYPE_CHECKING or __package__:
    from . import wrist_pairs as pairs
    from .interface import IMAGE_SHAPE
    from .vision_calibration import DEFAULT_DIR
    from .wrist_pairs import Row
else:
    import wrist_pairs as pairs
    from interface import IMAGE_SHAPE
    from vision_calibration import DEFAULT_DIR
    from wrist_pairs import Row


def _snapshot(camera: OpenCVCamera) -> tuple[int, np.ndarray]:
    # LeRobot 在同一把锁下替换图像对象和可用时刻。取完马上释放，不在锁内做编码或串口 I/O。
    with camera.frame_lock:
        stamp, frame = camera.latest_timestamp, camera.latest_frame
    if stamp is None or frame is None or not 0 <= time.perf_counter() - stamp < 1:
        raise RuntimeError("腕摄没有新画面，请检查 USB 和相机占用")
    if frame.shape != IMAGE_SHAPE or frame.dtype != np.uint8:
        raise ValueError("腕摄需要原始 640×480 RGB uint8 画面")
    return round(stamp * 1e9), frame


def capture_pair(
    camera: OpenCVCamera, sample: Callable[[], Row], max_skew_ms: float, *, diagnose_j4: bool = False
) -> tuple[Row, np.ndarray]:
    if TYPE_CHECKING or __package__:
        from . import pose
    else:
        import pose

    rows = pose.read_window(sample)
    stamp, frame = _snapshot(camera)
    image = frame.copy()
    rows.extend(pose.read_window(sample))
    return paired_state(rows, stamp, max_skew_ms, diagnose_j4=diagnose_j4), image


def paired_state(rows: list[Row], stamp: int, max_skew_ms: float = 20, *, diagnose_j4: bool = False) -> Row:
    """按同一主机时钟配对，两种采集入口都保存离画面最近的实测 FK。"""
    if TYPE_CHECKING or __package__:
        from . import pose
    else:
        import pose

    flags = [r["outside_model"] for r in rows]
    diagnostic = diagnose_j4 and pairs.j4_only(flags)
    spread = pose.check_still(rows, check_model=not diagnostic)
    times = [row["t_state_ns"] for row in rows]
    try:
        nearest, sync = pairs.timing(stamp, times, max_skew_ms)
    except ValueError as exc:
        raise pose.UnstableSampleError(str(exc)) from exc
    result = {
        **rows[nearest],
        **sync,
        "spread_deg": spread,
        "window_ns": times,
        "window_state": [r["state"] for r in rows],
    }
    if diagnostic:
        result["window_outside_model"] = flags
    return result


def _encode(row: Row, bgr: np.ndarray, name: str) -> tuple[bytes, str]:
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("腕摄 PNG 编码失败")
    entry = {**row, "image_file": name, "image_sha256": hashlib.sha256(encoded).hexdigest()}
    return encoded.tobytes(), json.dumps(entry, ensure_ascii=False, allow_nan=False)


def save_diagnostic(folder: Path, row: Row, bgr: np.ndarray) -> str:
    """只发布核对过的诊断目录，不触碰正式清单和采样编号。"""
    entry = {k: v for k, v in row.items() if k not in ("sample_id", "planned", "fit_count")}
    entry["split"] = "diagnostic"
    image, line = _encode(entry, bgr, "wrist.png")
    root = folder / "diagnostics"
    root.mkdir(exist_ok=True)
    target = root / f"j4_{row['t_image_available_ns']}"
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / target.name
        staging.mkdir()
        (staging / "wrist.png").write_bytes(image)
        (staging / "sample.json").write_text(line + "\n", encoding="utf-8")
        pairs.read_diagnostic(staging)
        staging.rename(target)
    return f"J4 超出模型范围，仅存诊断 diagnostics/{target.name}。不计入正式组，请换姿态重采"


def save_pair(folder: Path, row: Row, bgr: np.ndarray) -> None:
    """先写 OpenCV 原图，再原子更新正式清单。"""
    pairs.require_formal(row)
    name = f"wrist_{row['sample_id']:04d}.png"
    image, line = _encode(row, bgr, name)
    with (folder / name).open("xb") as image_file:
        image_file.write(image)
    manifest = folder / "pairs.jsonl"
    previous = manifest.read_text(encoding="utf-8") if manifest.exists() else ""
    staging = folder / ".pairs.tmp"
    with staging.open("x", encoding="utf-8") as out:
        out.write(previous + line + "\n")
    staging.replace(manifest)


def _save(folder: Path, row: Row, image: np.ndarray) -> str | None:
    """LeRobot 相机提供 RGB，写入 PNG 时只进行一次通道转换。"""
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if "window_outside_model" in row:
        return save_diagnostic(folder, row, bgr)
    save_pair(folder, row, bgr)
    return None


@contextmanager
def _triggers(camera: OpenCVCamera, preview: bool) -> Iterator[Callable[[str], bool]]:
    if not preview:

        def terminal(prompt: str) -> bool:
            while True:
                answer = input(f"{prompt}　回车采样，输入 done 结束 > ").strip()
                if answer in ("", "done"):
                    return answer == ""

        yield terminal
        return

    try:
        import tkinter as tk

        from PIL import Image, ImageTk
    except ImportError as exc:
        raise RuntimeError("预览需要 Tk 和 Pillow，也可改用 --no-preview 在终端采样") from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("无法打开预览窗口，可改用 --no-preview 在终端采样") from exc
    try:
        root.title("DualArmLab | Wrist · Enter to capture · Esc to finish")
        tile = tk.Label(root)
        tile.pack()
        label = tk.Label(root, wraplength=620)
        label.pack()
        keys: list[bool] = []
        root.bind("<Return>", lambda _: keys.append(True))
        root.bind("<Escape>", lambda _: keys.append(False))
        root.protocol("WM_DELETE_WINDOW", lambda: keys.append(False))

        def window(prompt: str) -> bool:
            label.config(text=f"{prompt}　静止后回车采样，Esc 结束")
            keys.clear()
            while not keys:
                _, rgb = _snapshot(camera)
                photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                tile.configure(image=photo)
                root.update()
                time.sleep(0.03)
            return keys[-1]

        yield window
    finally:
        root.destroy()


def _validate_args(args: argparse.Namespace) -> None:
    for label, name in (
        ("calibration-id", args.calibration_id),
        ("camera-id", args.camera_id),
        ("board-id", args.board_id),
    ):
        if not name or not name.strip() or name.strip() != name or name in (".", "..") or "/" in name:
            raise ValueError(f"请提供有效的 --{label}，与视觉组约定保持一致")
    if args.count < 1 or not 0 < args.max_skew_ms <= 100:
        raise ValueError("--count 应为正整数，--max-skew-ms 应在 (0, 100] 内")


def run(args: argparse.Namespace) -> None:
    if args.report:
        if (
            args.camera_id
            or args.board_id
            or args.output_dir
            or args.no_preview
            or args.count != pairs.TOTAL
            or args.max_skew_ms != 20
            or args.calibration_id != "C01"
        ):
            raise ValueError("--report 仅用于离线回读，不能和采集选项同时使用")
        pairs.report(args.report)
        return
    _validate_args(args)
    folder = (
        args.output_dir
        or DEFAULT_DIR.parent / args.calibration_id / f"wrist_{datetime.now():%Y%m%d_%H%M%S_%f}"
    ).expanduser()
    if folder.exists():
        raise ValueError(f"采集目录已存在，禁止覆盖 {folder}")
    if TYPE_CHECKING or __package__:
        from . import pose, record_video
    else:
        import pose
        import record_video
    specs = record_video.camera_specs(record_video.CONFIG, wrist_only=True)
    spec = specs["wrist"]
    if spec.rotation != 0 or [spec.width, spec.height] != pairs.IMAGE_WH:
        raise ValueError("腕摄标定需要未旋转的 640×480 原图")
    print("固定标定板，支撑好已卸力的从臂。只读从臂和腕摄，不控制机械臂。")
    count = 0
    with (
        pose.read_follower(pose.FollowerFK(), manual=True) as sample,
        record_video.open_cameras(specs) as cameras,
    ):
        wrist = cameras["wrist"]
        with _triggers(wrist, not args.no_preview) as trigger:
            folder.mkdir(mode=0o700, parents=True, exist_ok=False)
            print(f"本轮保存到 {folder}", flush=True)
            message = "请完整拍到标定板及方向标记"
            while count < args.count:
                info = pairs.sample_info(count + 1, args.count)
                split = info["split"]
                if not trigger(f"[{count + 1}/{args.count} · {split}] {message}"):
                    break
                try:
                    row, image = capture_pair(wrist, sample, args.max_skew_ms, diagnose_j4=True)
                except pose.UnstableSampleError as exc:
                    message = f"未保存，请重采。{exc}"
                    print(message, flush=True)
                    continue
                row.update(
                    **info,
                    calibration_id=args.calibration_id,
                    board_id=args.board_id,
                    camera_id=args.camera_id,
                    fps=spec.fps,
                    fourcc=spec.fourcc,
                )
                warning = _save(folder, row, image)
                if warning:
                    message = warning
                    print(message, flush=True)
                    continue
                count += 1
                message = f"已保存 {count} 组，时差 {row['delta_ms']:+.2f} ms。请换姿态"
                print(message, flush=True)
    if count or (folder / "diagnostics").exists():
        pairs.report(folder)
    else:
        raise ValueError("未采集样本。")
