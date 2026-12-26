"""采集浮窗。只在录像子进程的主线程显示已收到的 RGB 帧，不打开相机或串口。"""

from __future__ import annotations

import time
import tkinter as tk
from typing import TYPE_CHECKING

from PIL import Image, ImageTk

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

BG = "#101b2e"
STALE_SECONDS = 0.35


def fit_size(width: int, height: int, limit: tuple[int, int]) -> tuple[int, int]:
    """等比缩放，保留原图的四条边。"""
    scale = min(limit[0] / width, limit[1] / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


class WristPreview:
    def __init__(self, recording: bool, minimum: float, rate_text: Callable) -> None:
        self.minimum = minimum
        self.rate_text = rate_text
        self.mode = "录像" if recording else "测速"
        self.root = root = tk.Tk()
        root.title(f"DualArmLab  ·  {self.mode}预览")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.geometry("+32+105")
        root.protocol("WM_DELETE_WINDOW", root.iconify)
        self.dual = True
        self.large = False
        self.pinned = True
        self.tiles = {}
        self.headers = {}
        self.photos = {}
        self.stamps = {}
        self.shown = {}
        self.toolbar = tk.Frame(root, bg=BG)
        self.toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=6)

        def control(callback: Callable[[], None]) -> tk.Button:
            button = tk.Button(
                self.toolbar, bg="#263c54", fg="white", activebackground="#33516e",
                activeforeground="white", relief="flat", padx=10, pady=5, command=callback,
            )
            button.pack(side="left", padx=3)
            return button

        self.view = control(self.toggle_view)
        self.zoom = control(self.toggle_zoom)
        self.pin = control(self.toggle_pin)
        for col, key in enumerate(("wrist", "top")):
            self.headers[key] = tk.Label(root, bg=BG, fg="white", text="等待画面", font=("", 12))
            self.headers[key].grid(row=1, column=col, padx=6, pady=5)
            tile = tk.Label(root, bg=BG, fg="#ffbc71", bd=0, highlightthickness=0)
            tile.grid(row=2, column=col, padx=6, pady=(0, 8), sticky="n")
            self.tiles[key] = tile
        self.tiles["wrist"].bind("<Double-Button-1>", lambda _: self.toggle_view())
        root.attributes("-topmost", True)
        self._layout()
        root.update()

    def _layout(self) -> None:
        self.view.configure(text="只看腕摄" if self.dual else "显示双摄")
        self.zoom.configure(text="还原" if self.large else "放大")
        self.pin.configure(text="取消置顶" if self.pinned else "置顶")
        for widget in (self.headers["top"], self.tiles["top"]):
            if self.dual:
                widget.grid()
            else:
                widget.grid_remove()
        # 孪生页右边留给确认和停止采集。大图只改显示尺寸，不裁切。
        available = max(320, self.root.winfo_screenwidth() - 465)
        height = max(200, self.root.winfo_screenheight() - 285)
        side = min(320, available // 3) if self.dual else 0
        self.limits = {
            "wrist": (min(960 if self.large else 640, available - side), height),
            "top": (side, height),
        }
        self.shown.clear()

    def toggle_view(self) -> None:
        self.dual = not self.dual
        self._layout()

    def toggle_zoom(self) -> None:
        self.large = not self.large
        self._layout()

    def toggle_pin(self) -> None:
        self.pinned = not self.pinned
        self.root.attributes("-topmost", self.pinned)
        self._layout()

    def __call__(
        self, images: dict[str, np.ndarray], seconds: float, rates: dict[str, float | None],
        *, stamps: dict[str, float],
    ) -> None:
        self.stamps = stamps
        if self.root.state() != "normal":
            return
        self.root.title(f"DualArmLab  ·  腕摄预览  |  {self.mode} {seconds:.1f} 秒")
        for key, name in (("wrist", "腕摄"), ("top", "主摄")):
            if key == "top" and not self.dual:
                continue
            stamp = stamps[key]
            if self.shown.get(key) == stamp or time.perf_counter() - stamp > STALE_SECONDS:
                continue
            rate = rates[key]
            low = rate is not None and rate < self.minimum
            self.headers[key].configure(
                text=f"{name}   {self.rate_text(rate)}", fg="#ffbc71" if low else "white",
                wraplength=self.limits[key][0],
            )
            image = Image.fromarray(images[key])
            size = fit_size(*image.size, self.limits[key])
            if size != image.size:
                image = image.resize(size, Image.Resampling.BILINEAR)
            self.photos[key] = ImageTk.PhotoImage(image, master=self.root)
            self.tiles[key].configure(image=self.photos[key], text="")
            self.shown[key] = stamp

    def pump(self) -> None:
        now = time.perf_counter()
        for key, stamp in self.stamps.items():
            if now - stamp > STALE_SECONDS and self.shown.get(key) != -1:
                self.headers[key].configure(text="腕摄延迟" if key == "wrist" else "主摄延迟", fg="#ffbc71")
                self.tiles[key].configure(image="", text="等待新画面")
                self.shown[key] = -1
        self.root.update()

    def close(self) -> None:
        self.photos.clear()
        self.root.destroy()
