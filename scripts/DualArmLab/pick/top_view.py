"""共享 pick 已打开的主摄。显示端只收到 RGB 副本和只读标定，不拥有设备或控制接口。"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..interface import IMAGE_SHAPE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from lerobot.cameras.opencv import OpenCVCamera

    from ..vision_calibration import TopCalibration


def _latest(top: OpenCVCamera, previous: float) -> tuple[float, np.ndarray] | None:
    """采集线程逐帧替换数组。只取引用，不等待锁、不消费 new_frame_event。"""
    if not top.frame_lock.acquire(blocking=False):
        return None
    try:
        stamp, rgb = top.latest_timestamp, top.latest_frame
    finally:
        top.frame_lock.release()
    if stamp is None or stamp <= previous or rgb is None or rgb.shape != IMAGE_SHAPE:
        return None
    return stamp, rgb


def _validation_view(frame: np.ndarray, camera: TopCalibration, height: float) -> tuple[np.ndarray, dict]:
    """仅显示当前帧。单帧圈选不能替代主进程的六帧复核。"""
    from .rim_check import project
    from .scene import observe

    try:
        scene = observe(camera, [frame], height, snapshot=True, validation=True)
    except ValueError as exc:
        return frame.copy(), {"error": str(exc)}
    view = frame.copy()
    cv2.polylines(view, [np.rint(scene.rim.pixels).astype(np.int32)], True, (255, 200, 10), 2)
    for group, colour in ((scene.outside, (65, 240, 106)), (scene.inside, (20, 211, 255))):
        for cube in group:
            cv2.circle(view, tuple(np.rint(cube.pixel).astype(int)), 18, colour, 2, cv2.LINE_AA)
    for footprint in scene.obstacles:
        uv = project(camera, footprint.reshape(-1, 2), camera.table_d_m * 1000)
        cv2.polylines(view, [np.rint(uv).astype(np.int32)], True, (20, 140, 255), 2)
    label = "深蓝盒" if scene.rim.blue else "白盒"
    return view, {
        "outside": len(scene.outside),
        "inside_label": f"{label}  ·  {scene.inside_label}",
        "blocked": bool(scene.obstacles),
        "rim_colour": "blue" if scene.rim.blue else "white",
        "rim_px": scene.rim.pixels.tolist(),
        "count_reliable": scene.count_reliable,
    }


def _panel(
    rgb: np.ndarray, camera: TopCalibration, height: float, tracker, status: str, running: bool,
    validation: bool = False, *, review_info: dict | None = None,
):
    from PIL import Image, ImageDraw

    from .. import box_check
    from ..calibration.preview_text import _cjk_font, _lines
    from .scene import candidates

    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    diagnostic = review_info is not None
    if validation:
        view, info = _validation_view(frame, camera, height)
        if review_info is not None:
            review_info.update(info)
    else:
        view, info = box_check.review(camera, [frame], height, tracker, coordinate_frame="base")
    if "error" in info:
        for cube in candidates(camera, frame):
            cv2.circle(view, tuple(np.rint(cube.pixel).astype(int)), 18, (245, 245, 245), 2, cv2.LINE_AA)
    img = Image.new("RGB", (960, 480), "#101c29")
    img.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
    draw = ImageDraw.Draw(img)

    def line(y: int, message: str, size: int = 16, color: str = "#c2d5e7") -> None:
        font = _cjk_font(size, size >= 19) or _cjk_font(size, False)
        if font is None:
            return
        for i, text in enumerate(_lines(message, font, 286)[:3]):
            draw.text((658, y + i * (size + 4)), text, font=font, fill=color)

    line(15, "标定验证复核" if diagnostic else "主摄实时画面", 23, "#ffffff")
    line(
        55,
        "未通过  ·  末帧仅供复核" if diagnostic else (
            "实机模式  ·  注意机械臂运动" if running else "只读预检  ·  不启动机械臂"
        ),
        17,
        "#ffcc79" if running else "#78dfbd",
    )
    draw.line((658, 91, 939, 91), fill="#385166")
    outside = info.get("outside")
    line(103, f"盒外估计 {outside} 块" if outside is not None else "盒外待确认", 19, "#83f99c")
    line(142, info.get("inside_label", "盒内待确认"), 16, "#ffda7c")
    line(191, "蓝线  盒口估计      橙框  待复核")
    line(218, "绿圈  盒外方块      黄圈  盒内估计")
    if validation:
        line(245, "框外轮廓待核对" if info.get("blocked") else "白圈  候选物块    单帧示意")
    else:
        line(245, "白圈  候选物块      虚线  旧框位")
    draw.line((658, 283, 939, 283), fill="#385166")
    line(293, "程序状态", 17, "#8ecfff")
    line(324, status, 16, "#ffffff")
    if diagnostic:
        line(401, "本次验证停止，请复核终端记录", 15, "#ffcc79")
    else:
        line(401, "实时标记仅供观察，以终端为准", 15, "#ffcc79")
        line(435, "Q  仅关窗口    终端 Ctrl+C  中止", 15)
    return img


def _window(
    camera: TopCalibration, height: float, running: bool, pixels, stamp, message, mutex, ready, end,
    validation: bool,
) -> None:
    """spawn 子进程独立运行 Tk 和视觉复核，预览用的轮廓不能反向参与控制。"""
    import tkinter as tk

    from PIL import ImageTk

    from .box_review import Tracker

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(os, "nice"):
        os.nice(5)
    cv2.setNumThreads(1)
    root = tk.Tk()
    root.title("DualArmLab  |  主摄实时检测  |  Q 仅关闭画面")
    w = max(640, min(1200, root.winfo_screenwidth() - 80, (root.winfo_screenheight() - 130) * 2))
    root.geometry(f"{w}x{w // 2}")
    tile = tk.Label(root, bg="#101c29", fg="white", text="Waiting for top camera ...", borderwidth=0)
    tile.pack(expand=True, fill="both")
    root.protocol("WM_DELETE_WINDOW", root.quit)
    for key in ("q", "Q", "<Escape>"):
        root.bind(key, lambda _: root.quit())
    tracker = Tracker()
    last = 0.0

    def refresh() -> None:
        nonlocal last
        if end.value:
            root.quit()
            return
        root.after(60, refresh)
        with mutex:
            current = stamp.value
            frame = np.frombuffer(pixels, np.uint8).reshape(IMAGE_SHAPE).copy() if current > last else None
            status = message.value.decode()
        if time.perf_counter() - current > 1.0:
            tile.configure(image="", text="Waiting for fresh frames ...")
            return
        if frame is None:
            return
        last = current
        panel = _panel(frame, camera, height, tracker, status, running, validation)
        if time.perf_counter() - current > 1.0:
            tile.configure(image="", text="Waiting for fresh frames ...")
            return
        width = max(2, min(tile.winfo_width(), tile.winfo_height() * 2))
        photo = ImageTk.PhotoImage(panel.resize((width, width // 2)))
        tile.configure(image=photo)
        tile.image = photo
        if not ready.value:
            ready.value = True

    root.after(60, refresh)
    try:
        root.mainloop()
    finally:
        root.destroy()


@contextmanager
def show_top(
    top: OpenCVCamera, camera: TopCalibration, height: float, *, running: bool, validation: bool = False
) -> Iterator[Callable[[str], None]]:
    """单槽共享画面。只在上力前等待首帧。关闭窗口不影响终端、串口或原采集线程。"""
    ctx = mp.get_context("spawn")
    pixels = ctx.RawArray("B", int(np.prod(IMAGE_SHAPE)))
    stamp = ctx.RawValue("d", 0)
    message = ctx.RawArray("c", 1024)
    mutex = ctx.Lock()
    ready, end = ctx.RawValue("b", 0), ctx.RawValue("b", 0)
    window = ctx.Process(
        target=_window,
        args=(camera, height, running, pixels, stamp, message, mutex, ready, end, validation),
        daemon=True,
    )
    status = "正在采集主摄画面"
    stop = threading.Event()

    def report(text: str) -> None:
        nonlocal status
        status = text[:200]

    def feed() -> None:
        target = np.frombuffer(pixels, np.uint8).reshape(IMAGE_SHAPE)
        previous = 0.0
        while not stop.wait(0.06) and window.is_alive():
            sample = _latest(top, previous)
            if sample is None or not mutex.acquire(False):
                continue
            try:
                previous, frame = sample
                np.copyto(target, frame)
                stamp.value = previous
                message.value = status.encode()
            finally:
                mutex.release()

    window.start()
    thread = threading.Thread(target=feed, name="pick-top-display", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not ready.value:
            if not window.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("主摄显示窗口未就绪，请检查图形桌面或去掉 --show-top")
            time.sleep(0.05)
        print("主摄共享窗口已打开。Q 只关画面，停止程序请在终端按 Ctrl+C。", flush=True)
        yield report
    finally:
        stop.set()
        end.value = True
        thread.join(timeout=0.5)
        window.join(timeout=1)
        if window.is_alive():
            window.terminate()
            window.join(timeout=1)
