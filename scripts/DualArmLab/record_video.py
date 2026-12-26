# 用途  双摄分别录像。加 --teleop 后，只有双路已录制且在终端手动确认才启动真实遥操。
# 环境  仓库根目录，conda activate dualarmlab。默认保存到 ~/dualarmlab-videos/，不上传。
# 配置  读取 configs/DualArmLab/so101.yaml 的 wrist、top，不占用电脑内置相机。
# 入口  so101.py video 或直接运行本文件，参数相同。
# 帮助  python scripts/DualArmLab/so101.py video --help
# 示例  python scripts/DualArmLab/so101.py video --seconds 60
# 说明  --measure-only 不保存图像。--teleop 要求两路录像正常且在终端确认。
"""双机位本地录像。录像进程不连接机械臂，遥操沿用 so101.py 的预检、跟随与退出流程。"""

from __future__ import annotations

import argparse
import csv
import fcntl
import multiprocessing as mp
import re
import signal
import struct
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import draccus
import numpy as np
import yaml

from lerobot.cameras import CameraConfig
from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.utils.import_utils import _av_available, require_package

if TYPE_CHECKING or _av_available:
    import av

if TYPE_CHECKING or __package__:
    from .calibration.cameras import local_camera_paths
    from .interface import SO101_CONFIG
    from .manual_collect import MIN_FPS
else:
    from calibration.cameras import local_camera_paths
    from interface import SO101_CONFIG
    from manual_collect import MIN_FPS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from multiprocessing.sharedctypes import Synchronized
    from multiprocessing.synchronize import Event

CONFIG = SO101_CONFIG
VIEWS = {"wrist": "腕摄", "top": "主摄"}
TIME_BASE = Fraction(1, 90000)
FRAME_TIMEOUT = 1.0


def camera_specs(path: Path, *, wrist_only: bool = False) -> dict[str, OpenCVCameraConfig]:
    """默认配置优先使用本机绑定的机位。腕摄标定不要求主摄在线。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["robot"]["cameras"]
    ports = local_camera_paths() if path == CONFIG else {}
    roles = ("wrist",) if wrist_only else tuple(VIEWS)
    if ports and not set(roles).issubset(ports):
        if wrist_only:
            raise ValueError("当前仅绑定主摄，腕摄采集需要绑定腕摄")
        raise ValueError("当前为单摄测试模式，双摄录像需要分别绑定主摄和腕摄")
    specs: dict[str, OpenCVCameraConfig] = {}
    for key in roles:
        label = VIEWS[key]
        if key not in raw:
            raise ValueError(f"配置缺少{label} {key}")
        if ports:
            raw[key]["index_or_path"] = ports[key]
        spec = draccus.decode(CameraConfig, raw[key])
        if not isinstance(spec, OpenCVCameraConfig) or not isinstance(spec.index_or_path, Path):
            raise ValueError(f"{label} 需要 OpenCV 和固定的 V4L2 设备路径")
        device = spec.index_or_path
        node = device.resolve()
        match = re.fullmatch(r"/dev/video(\d+)", str(node))
        if not match or not device.is_char_device():
            raise ValueError(f"未找到{label} {device}，请检查 USB 连接和设备路径")
        if not (spec.width and spec.height and spec.fps):
            raise ValueError(f"请配置{label}的宽度、高度和帧率")
        specs[key] = replace(spec, index_or_path=int(match[1]), color_mode=ColorMode.RGB)
    if wrist_only:
        # 本机只绑定腕摄时主摄已禁用，不能再用默认主摄路径判重。
        top = ports.get("top")
        if not ports and isinstance(raw.get("top"), dict):
            top = raw["top"].get("index_or_path")
        duplicate = isinstance(top, str) and Path(top).resolve() == Path(
            f"/dev/video{specs['wrist'].index_or_path}"
        )
    else:
        duplicate = specs["top"].index_or_path == specs["wrist"].index_or_path
    if duplicate:
        raise ValueError("两路指向同一相机，请核对设备路径")
    return specs


@contextmanager
def video_writer(
    path: Path, width: int, height: int, fps: int
) -> Iterator[Callable[[np.ndarray, int], None]]:
    """各原片保留实际采集时间，分片 MP4 每隔一个关键帧落盘。"""
    require_package("av", "av-dep")
    options = {"movflags": "frag_keyframe+empty_moov+default_base_moof", "flush_packets": "1"}
    with av.open(str(path), "w", options=options) as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = stream.time_base = TIME_BASE
        stream.codec_context.thread_count = 2
        stream.gop_size = fps
        stream.options = {"crf": "17", "preset": "veryfast", "tune": "zerolatency"}

        def write(image: np.ndarray, pts: int) -> None:
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = pts, TIME_BASE
            for packet in stream.encode(frame):
                output.mux(packet)

        try:
            yield write
        finally:
            for packet in stream.encode():
                output.mux(packet)


# Linux videodev2.h 和 v4l2-controls.h，struct v4l2_control { __u32 id; __s32 value; }。
_VIDIOC_G_CTRL = 0xC008561B
_VIDIOC_S_CTRL = 0xC008561C
_EXPOSURE_AUTO_PRIORITY = 0x009A0903


def _dynamic_rate(fd: int, value: int | None = None) -> int:
    """仅设置自动曝光能否降低帧率，不修改曝光时间、增益或亮度。"""
    buf = bytearray(struct.pack("=Ii", _EXPOSURE_AUTO_PRIORITY, value or 0))
    if value is not None:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, buf)
    fcntl.ioctl(fd, _VIDIOC_G_CTRL, buf)
    return struct.unpack("=Ii", buf)[1]


@contextmanager
def wrist_frame_rate(index: int) -> Iterator[Callable[[], None]]:
    """启动视频流前设置，打开双摄后复核。用同一描述符恢复，避免热拔插后写到别的设备。"""
    with ExitStack() as stack:
        try:
            device = stack.enter_context(Path(f"/dev/video{index}").open("r+b", buffering=0))
            fd = device.fileno()
            original = _dynamic_rate(fd)
        except OSError as exc:
            print(f"腕摄动态帧率不可用，沿用原设置。请观察预览帧率。{exc}", flush=True)
            yield lambda: None
            return

        def verify() -> None:
            try:
                if _dynamic_rate(fd) == 0 or _dynamic_rate(fd, 0) == 0:
                    print("腕摄动态降帧开关已关闭，实际帧率以预览为准。", flush=True)
                else:
                    print("腕摄动态帧率设置未生效，请观察预览帧率。", flush=True)
            except OSError as exc:
                print(f"腕摄动态帧率回读失败。{exc}", flush=True)

        try:
            if original == 1:
                try:
                    _dynamic_rate(fd, 0)
                except OSError as exc:
                    print(f"腕摄动态帧率预设失败，打开后再检查。{exc}", flush=True)
            yield verify
        finally:
            if original == 1:
                try:
                    if _dynamic_rate(fd, original) != original:
                        print("腕摄动态帧率未恢复，请复核相机设置。", file=sys.stderr, flush=True)
                except OSError as exc:
                    print(f"腕摄动态帧率恢复失败。{exc}", file=sys.stderr, flush=True)


def _preview_rate(timestamps: deque[float], now: float) -> float | None:
    """按最近两秒实际接收的新帧估计，未积累一秒数据时等待。"""
    if len(timestamps) < 2 or now - timestamps[0] < 0.99:
        return None
    end = max(timestamps[-1], now - 1 / MIN_FPS)
    return (len(timestamps) - 1) / (end - timestamps[0])


def _rate_text(rate: float | None) -> str:
    if rate is None:
        return "测速中"
    warning = f"  ·  低于 {MIN_FPS:g}，请检查补光" if rate < MIN_FPS else ""
    return f"{rate:.2f} FPS{warning}"


def preview_window(*, recording: bool):
    if __package__:
        from .wrist_preview import WristPreview
    else:
        from wrist_preview import WristPreview

    return WristPreview(recording, MIN_FPS, _rate_text)


def record(
    cameras: dict[str, OpenCVCamera],
    folder: Path,
    stop: Event,
    heartbeat: Synchronized,
    preview: bool,
    *,
    measure_only: bool = False,
    seconds: int | None = None,
) -> None:
    """两路共用单调时钟，以接收时间计时，丢帧不加速或缩短另一条轨道。"""
    if not preview:
        return _record(cameras, folder, stop, heartbeat, None, measure_only, seconds)

    # Tk 留在主线程。录像不等待绘制，缓冲只保留一份最新的帧引用，不改写原始数组。
    show = preview_window(recording=not measure_only)
    latest = deque(maxlen=1)
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dual-record") as pool:
            worker = pool.submit(_record, cameras, folder, stop, heartbeat, latest, measure_only, seconds)
            try:
                while not worker.done() or latest:
                    if latest:
                        images, elapsed, rates, stamps = latest.popleft()
                        show(images, elapsed, rates, stamps=stamps)
                    show.pump()
                    wait([worker], timeout=0.01)
                worker.result()
            finally:
                if not worker.done():
                    stop.set()
    finally:
        show.close()


def _record(
    cameras: dict[str, OpenCVCamera],
    folder: Path,
    stop: Event,
    heartbeat: Synchronized,
    latest: deque | None,
    measure_only: bool,
    seconds: int | None,
) -> None:
    parent = mp.parent_process()
    with ExitStack() as stack:
        timing = stack.enter_context((folder / "时间戳.csv").open("x", encoding="utf-8-sig", newline=""))
        log = csv.writer(timing)
        log.writerow(["机位", "帧序号", "收到画面_相对秒", "原片时间_秒", "主机可用时间_ns"])
        writers = {}
        pools = {}
        pending: dict[str, deque[tuple[float, Future[None]]]] = {key: deque() for key in cameras}
        for key, cam in cameras.items():
            if measure_only:
                continue
            height, width = cam.read_latest(max_age_ms=1000).shape[:2]
            writers[key] = stack.enter_context(
                video_writer(folder / f"{key}.mp4", width, height, int(cam.fps))
            )
            # 每个编码器由自己的单线程顺序写入。先排空工作线程，再封装 MP4。
            pools[key] = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix=key))
        start = time.perf_counter()
        last = dict.fromkeys(cameras, start)
        counts = dict.fromkeys(cameras, 0)
        completed = last.copy()
        recent: dict[str, deque[float]] = {key: deque() for key in cameras}
        images = {}
        next_preview = start
        announced = False
        while not stop.is_set() and (parent is None or parent.is_alive()):
            if seconds is not None and time.perf_counter() - start >= seconds:
                break
            for key, cam in cameras.items():
                queue = pending[key]
                while queue and queue[0][1].done():
                    finished_at, future = queue.popleft()
                    future.result()
                    completed[key] = finished_at
                with cam.frame_lock:
                    stamp, frame = cam.latest_timestamp, cam.latest_frame
                if stamp is None or frame is None or time.perf_counter() - stamp > FRAME_TIMEOUT:
                    raise RuntimeError(f"{VIEWS[key]}连续 1 秒没有新画面，请检查 USB 连接")
                if stamp <= last[key]:
                    continue
                # 两路首帧 PTS 各为 0，之后共用 start。跨设备配对使用 CSV 中的主机时间。
                pts = round((stamp - start) / TIME_BASE) if counts[key] else 0
                if measure_only:
                    completed[key] = stamp
                else:
                    # 有界积压，避免磁盘停顿时无限缓存，或把排队当作写入成功。
                    if len(queue) >= 4:
                        finished_at, future = queue.popleft()
                        future.result(timeout=FRAME_TIMEOUT)
                        completed[key] = finished_at
                    queue.append((stamp, pools[key].submit(writers[key], frame, pts)))
                log.writerow(
                    [
                        VIEWS[key],
                        counts[key],
                        f"{stamp - start:.6f}",
                        "" if measure_only else f"{pts * float(TIME_BASE):.6f}",
                        round(stamp * 1e9),
                    ]
                )
                if latest is not None or not announced:
                    stamps = recent[key]
                    stamps.append(stamp)
                    while stamps[0] < stamp - 2.0:
                        stamps.popleft()
                counts[key] += 1
                last[key], images[key] = stamp, frame
            # 等两个编码器都写出首个完整视频分片，不能把空的 MP4 文件头当成就绪。
            if all(counts[key] - len(pending[key]) > cam.fps for key, cam in cameras.items()):
                now = time.perf_counter()
                if not announced:
                    # 在父进程出现遥操确认提示前只打印一次，避免打断交互终端。
                    rates = (f"{VIEWS[k]} {_rate_text(_preview_rate(v, now))}" for k, v in recent.items())
                    print("启动实测  " + "  /  ".join(rates), flush=True)
                    announced = True
                heartbeat.value = min(completed.values())
                if latest is not None and now >= next_preview:
                    rates = {k: _preview_rate(v, now) for k, v in recent.items()}
                    latest.append((images.copy(), now - start, rates, last.copy()))
                    next_preview = now + 1 / 30
            stop.wait(0.002)
        for key, queue in pending.items():
            for stamp, future in queue:
                future.result(timeout=FRAME_TIMEOUT)
                completed[key] = stamp
        if all(counts[key] > cam.fps for key, cam in cameras.items()):
            heartbeat.value = min(completed.values())


@contextmanager
def open_cameras(specs: dict[str, OpenCVCameraConfig]) -> Iterator[dict[str, OpenCVCamera]]:
    """每路各等首帧最多 6 秒，任一路失败时关闭已连接的相机。"""
    with ExitStack() as stack:
        cameras = {}
        for key, spec in specs.items():
            print(
                f"打开{VIEWS[key]} /dev/video{spec.index_or_path}  {spec.width}×{spec.height}  {spec.fps} FPS",
                flush=True,
            )
            cam = OpenCVCamera(spec)
            cam.connect(warmup=False)
            stack.callback(cam.disconnect)
            try:
                cam.async_read(timeout_ms=6000)
            except TimeoutError as exc:
                raise TimeoutError(f"{VIEWS[key]}等了 6 秒还没有首帧") from exc
            cameras[key] = cam
        yield cameras


def camera_process(folder: Path, stop: Event, heartbeat: Synchronized, args: argparse.Namespace) -> None:
    # Ctrl+C 由主进程处理，等遥操清理完毕再封装两份视频。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        specs = camera_specs(CONFIG)
        with wrist_frame_rate(int(specs["wrist"].index_or_path)) as verify, open_cameras(specs) as cameras:
            verify()
            if not stop.is_set():
                record(
                    cameras,
                    folder,
                    stop,
                    heartbeat,
                    not args.no_preview,
                    measure_only=args.measure_only,
                    seconds=args.seconds,
                )
    except Exception as exc:
        print(
            f"\n双摄录像中断。{exc}\n若遥操已启动，仍需在终端按 Ctrl+C 停止遥操。",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1) from exc
    finally:
        heartbeat.value = 0.0


def confirm_teleop(healthy: Callable[[], bool], launch: Callable[[], None], *, preview: bool = True) -> bool:
    if not healthy():
        raise RuntimeError("双摄未就绪，未启动遥操")
    if preview:
        print("请核对左侧腕摄和右侧主摄。手机录像可选，仅供展示或复核。")
    else:
        print("已关闭预览，请确认本轮已核对双摄机位。")
    print("支撑好从臂，清空运动范围，手离开从臂和夹口。")
    answer = input("在本终端输入 y 并回车，启动真机遥操（对齐后立即上力跟随）。其他输入结束录像 > ")
    if answer.strip().lower() != "y":
        print("已取消遥操。")
        return False
    if not healthy():
        raise RuntimeError("双摄录像已中断，未启动遥操")
    launch()
    return True


class GuardStop(SystemExit):
    """双摄已正常结束的 J2 保护停机。仅 collect 可补登记，退出码仍为失败。"""

    def __init__(self, folder: Path, reason: str) -> None:
        super().__init__(1)
        self.folder = folder
        self.reason = reason


def run(args: argparse.Namespace) -> Path | None:
    if args.teleop:
        if not sys.stdin.isatty():
            raise ValueError("真机遥操需要在交互终端中手动确认")
        import termios

        if TYPE_CHECKING or __package__:
            from . import devices, so101
        else:
            import devices
            import so101

        devices.check_capture_buses()

    folder = Path.home() / "dualarmlab-videos" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"本次双摄目录  {folder}", flush=True)
    ctx = mp.get_context("spawn")
    stop, heartbeat = ctx.Event(), ctx.Value("d", 0.0)
    worker = ctx.Process(target=camera_process, args=(folder, stop, heartbeat, args))

    def healthy() -> bool:
        return (
            worker.is_alive()
            and heartbeat.value > 0
            and time.perf_counter() - heartbeat.value < FRAME_TIMEOUT
        )

    confirmed = False
    guard_reason = None
    worker.start()
    try:
        while worker.is_alive() and not heartbeat.value:
            worker.join(0.1)
        if not healthy():
            raise RuntimeError("双摄未能开始录像")
        if args.teleop:
            # 忽略相机启动前粘贴或误输入的字符，只接受看到就绪提示后的确认。
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        mode = "只测帧率，不保存画面" if args.measure_only else "正在分别录制 wrist.mp4 和 top.mp4"
        print(f"双摄已就绪，{mode}。可在本终端按 Ctrl+C 停止。", flush=True)
        if args.teleop:

            def launch() -> None:
                nonlocal guard_reason
                try:
                    so101.main(["teleoperate"], video_id=folder.name, video_ready=healthy)
                except SystemExit as exc:
                    # so101.main 通过 parser.exit(1) 报告遥操错误，保留原始原因交给日志复核。
                    cause = exc.__context__
                    if not (
                        exc.code == 1
                        and type(cause) is ValueError
                        and str(cause).startswith("J2 目标 ")
                        and healthy()
                    ):
                        raise
                    guard_reason = f"ValueError {cause}"

            confirmed = confirm_teleop(healthy, launch, preview=not args.no_preview)
        else:
            worker.join()
    except (KeyboardInterrupt, EOFError):
        print("\n正在结束录像。")
    finally:
        stop.set()
        worker.join(10)
        forced = worker.is_alive()
        if forced:
            worker.terminate()
            worker.join()
        if worker.exitcode == 0 and not forced:
            print(f"双摄进程已结束。目录  {folder}")
        else:
            print(f"录像异常，请核对目录中的文件  {folder}", file=sys.stderr)
    if worker.exitcode != 0 or forced:
        raise SystemExit(1)
    if guard_reason:
        raise GuardStop(folder, guard_reason)
    if TYPE_CHECKING or __package__:
        from .video_stats import report
    else:
        from video_stats import report
    report(folder)
    return folder if confirmed else None


if __name__ == "__main__":
    if TYPE_CHECKING or __package__:
        from . import so101
    else:
        import so101
    so101.main(["video", *sys.argv[1:]])
