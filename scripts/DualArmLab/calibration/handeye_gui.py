# 用途  在图形界面预览腕摄和关节读数，手动采集固定板手眼标定数据。
# 环境  仓库根目录，conda activate dualarmlab。需 Tk、腕摄内参和从臂校准。
# 入口  由 so101.py wrist-capture 按轮次启动。
# 帮助  python scripts/DualArmLab/so101.py wrist-capture --help
# 示例  python scripts/DualArmLab/so101.py wrist-capture --round 1 --session W01
# 说明  只读卸力的从臂和腕摄。Enter 或 S 采样，Q 退出。新会话的 J4 诊断不占正式编号。
"""Single-owner Tk preview for the existing C01 eye-in-hand collector."""

import time
import tkinter as tk
from collections.abc import Callable
from contextlib import ExitStack
from tkinter import simpledialog

import cv2
import numpy as np

from ..joints import joint_label
from ..wrist_pairs import FIT, TOTAL
from . import board, visual
from .handeye import j4_diagnostic_allowed, joint_status
from .preview_text import PreviewText, preview_size

BG, PANEL, TEXT, MUTED = "#0d1420", "#182437", "#edf4ff", "#b6c6d9"
GREEN, GOLD, RED, BLUE = "#60e2b3", "#ffcb74", "#ff9292", "#77c6ff"


def hint(reason: str) -> str:
    if "found none" in reason:
        return "未识别 ID7。请将腕摄对准标定板。\n让方码和白边完整入镜，避开反光。"
    if "too small" in reason:
        return "ID7 太小。保持整板入镜，适当缩短拍摄距离。"
    if "ring groups" in reason:
        return "已找到 ID7。请让五个外圈完整入镜。\n检查手或夹爪有没有挡住圆环。"
    if "Duplicate direction" in reason:
        return "画面里有多个方向码，请只保留一张标定板。"
    return reason


class TeachDialog(simpledialog.Dialog):
    """Use the same Chinese font for the confirmation, with cancel as the default."""

    def body(self, master: tk.Frame) -> None:
        self.configure(bg=PANEL)
        self.text = PreviewText(master, 17)
        prompt = tk.Label(
            master,
            bg=PANEL,
            fg=TEXT,
            justify="left",
            padx=12,
            pady=10,
            text=(
                "请确认从臂已卸力并托稳，允许手动示教。\n"
                "腕摄与工具刚性同转，板和底座已固定。\n"
                "续采时安装与板位均未变化。\n\n现在开始只读关节角度？"
            ),
        )
        self.text.style(prompt, 11, False)
        prompt.pack()

    def buttonbox(self) -> None:
        for caption, command, color in (("取消", self.cancel, MUTED), ("确认连接", self.ok, BLUE)):
            button = tk.Button(self, text=caption, command=command, bg=color, fg=BG, relief="flat", bd=6)
            self.text.style(button, 11, True)
            button.pack(side="right", padx=10, pady=(0, 12))
        self.bind("<Escape>", self.cancel)
        self.bind("<Return>", self.cancel)

    def apply(self) -> None:
        self.result = True


class Panel:
    def __init__(self, win, folder, setup, intr, digest, tools, fk, connect, save):
        self.win, self.folder, self.setup, self.intr = win, folder, setup, intr
        self.tools, self.digest, self.fk = tools, digest, fk
        self.connect, self.save = connect, save
        self.camera, self.arm = ExitStack(), ExitStack()
        self.read = self.sample = None
        self.k = np.array(intr["camera_matrix"])
        self.d = np.array(intr["distortion_coefficients"])
        self.last = self.last_save = 0.0
        self.joints_ok = self.found = self.busy = False
        self.text = PreviewText(win, 18)
        self.covers: dict[tk.Button, tk.Label] = {}
        win.title(f"DualArmLab   ·   腕摄手眼标定   /   {folder.name}")
        win.configure(bg=BG)
        win.geometry(f"{min(1350, win.winfo_screenwidth() - 40)}x{min(890, win.winfo_screenheight() - 90)}")
        win.minsize(880, 590)
        win.protocol("WM_DELETE_WINDOW", win.quit)
        for key in ("<Escape>", "q", "Q"):
            win.bind(key, lambda e: win.quit())
        for key in ("<Return>", "<KP_Enter>", "s", "S"):
            win.bind(key, lambda e: self.capture())

        head = tk.Frame(win, bg=BG)
        head.pack(fill="x", padx=20, pady=(13, 10))
        self.label(head, "腕摄手眼标定", 17, TEXT, True).pack(side="left")
        self.label(head, f"    {folder.name}   /   640 × 480   /   只读", 11, BLUE).pack(side="left")
        self.progress = self.label(head, "", 12, GREEN, True)
        self.progress.pack(side="right")
        self.status_progress()
        foot = tk.Frame(win, bg=BG)
        foot.pack(side="bottom", fill="x", padx=20, pady=12)
        self.button(foot, "退出   Q", win.quit, MUTED).pack(side="right")
        self.notice = self.label(foot, "先确认画面来自腕摄。固定板和底座，始终托稳从臂。", 11, MUTED)
        self.notice.pack(side="left", fill="x", expand=True)
        self.notice.bind("<Configure>", lambda e: self.text.wrap(self.notice, max(e.width - 12, 120)))

        self.side = side = tk.Frame(win, bg=PANEL, width=372)
        side.pack(side="right", fill="y", padx=(10, 20))
        side.pack_propagate(False)
        self.snap = self.button(side, "采集本组   Enter", self.capture, GREEN)
        self.snap.pack(side="bottom", fill="x", padx=15, pady=(5, 14))
        self.enable(self.snap, False)
        self.link = self.button(side, "确认示教并连接从臂", self.link_arm, BLUE)
        self.link.pack(side="bottom", fill="x", padx=15, pady=4)
        self.enable(self.link, False)
        self.vision = self.label(side, "正在打开腕摄…", 12, GOLD, True)
        self.vision.pack(anchor="w", padx=15, pady=(14, 2))
        self.tip = self.label(side, "等待画面", 10, MUTED)
        self.tip.pack(fill="x", padx=15)
        self.arm_status = self.label(side, "从臂未连接", 12, BLUE, True)
        self.arm_status.pack(anchor="w", padx=15, pady=(9, 3))
        table = tk.Frame(side, bg=PANEL)
        table.pack(fill="x", padx=15)
        for col, (title, weight) in enumerate((("关节", 3), ("当前角度", 6), ("FK 模型范围", 10))):
            table.grid_columnconfigure(col, weight=weight, uniform="joint")
            self.label(table, title, 10, MUTED).grid(row=0, column=col, sticky="w", pady=3)
        self.joints = []
        for i, (name, (low, high)) in enumerate(fk.limits.items(), start=1):
            self.label(table, joint_label(name), 11, MUTED, True).grid(row=i, column=0, sticky="w", pady=3)
            angle = self.label(table, "—", 11, TEXT, True)
            angle.grid(row=i, column=1, sticky="w")
            limits = self.label(table, f"{low:.1f}° ～ {high:.1f}°", 10, MUTED)
            limits.grid(row=i, column=2, sticky="w")
            self.joints.append(angle)
        self.video = tk.Label(win, bg="#050a11", bd=0, padx=0, pady=0)
        self.video.pack(fill="both", expand=True, padx=(20, 0))
        self.placeholder = self.label(self.video, "等待腕摄画面", 12, MUTED)
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        win.bind("<Configure>", self.resize)
        win.after(75, self.open_camera)

    def label(self, parent: tk.Misc, text: str, size: int, color: str, bold: bool = False) -> tk.Label:
        widget = tk.Label(
            parent, text=text, anchor="w", justify="left", bg=parent["bg"], fg=color, bd=0, padx=0, pady=0
        )
        self.text.style(widget, size, bold)
        return widget

    def button(self, parent: tk.Misc, text: str, fn: Callable[[], None], color: str) -> tk.Button:
        widget = tk.Button(
            parent,
            text=text,
            command=fn,
            bg=color,
            fg=BG,
            activebackground=TEXT,
            relief="flat",
            cursor="hand2",
            bd=8,
            highlightthickness=0,
            takefocus=False,
        )
        self.text.style(widget, 11, True)
        return widget

    def enable(self, button: tk.Button, enabled: bool) -> None:
        # Tk stipples disabled bitmaps. Show a legible caption while keeping the real button disabled.
        if enabled:
            if button in self.covers:
                self.covers[button].place_forget()
            button.configure(state="normal")
        else:
            button.configure(state="disabled")
            if button not in self.covers:
                cover = self.label(button, "", 11, MUTED, True)
                cover.configure(bg="#263951", anchor="center", cursor="arrow")
                self.covers[button] = cover
            cover = self.covers[button]
            self.text.set(cover, button.cget("text"))
            cover.place(relwidth=1, relheight=1, bordermode="outside")

    def resize(self, event: tk.Event) -> None:
        if event.widget is self.win:
            pixels = max(12, min(30, event.width // 72, event.height // 44))
            self.side.configure(width=19 * pixels + 30)
            self.text.wrap(self.tip, 19 * pixels)
            self.text.resize(pixels)

    def status_progress(self):
        n = len(self.tools)
        stage = "求解组" if n < FIT else "留出验证"
        text = f"{stage}   P{n + 1:02d}     已保存 {n} / {TOTAL}" if n < TOTAL else "已完成   25 / 25"
        self.text.set(self.progress, text)

    def open_camera(self):
        self.enable(self.link, False)
        try:
            self.read, _ = self.camera.enter_context(visual.stream(self.setup, self.intr))
        except Exception as exc:
            self.camera_error(exc)
            return
        self.text.set(self.link, "确认示教并连接从臂")
        self.link.configure(command=self.link_arm)
        self.enable(self.link, True)
        self.text.set(self.notice, "确认画面来自腕摄。固定五圆板和底座，始终托稳从臂。", MUTED)
        self.tick()

    def drop_arm(self):
        self.sample = None
        self.joints_ok = False
        self.enable(self.snap, False)
        self.text.set(self.arm_status, "从臂未连接", GOLD)
        for label in self.joints:
            self.text.set(label, "—", MUTED)
        self.text.set(self.link, "确认示教并连接从臂")
        self.link.configure(command=self.link_arm)
        self.enable(self.link, True)
        self.arm.close()

    def camera_error(self, exc):
        self.read = None
        self.drop_arm()
        self.camera.close()
        self.video.configure(image="")
        self.text.set(self.placeholder, "腕摄未连接，请关闭旧采集窗口后重试")
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        self.text.set(self.vision, "腕摄未连接", RED)
        self.text.set(self.tip, "旧终端若仍在采集，输入 q 并回车。请勿同时运行两个采集程序。")
        self.text.set(self.notice, str(exc), RED)
        self.text.set(self.link, "重试打开腕摄")
        self.link.configure(command=self.open_camera)
        self.enable(self.link, True)

    def link_arm(self):
        if not self.read or self.sample or self.busy:
            return
        self.busy = True
        try:
            if not TeachDialog(self.win, "手动示教确认").result or not self.read:
                return
            self.sample = self.arm.enter_context(self.connect(self.fk, manual=True))
            self.text.set(self.link, "从臂已连接  ·  只读")
            self.enable(self.link, False)
            self.text.set(self.notice, "保持托稳。停稳后按回车或 S 采集，Q 退出。", TEXT)
            self.last = 0.0
        except Exception as exc:
            self.drop_arm()
            self.text.set(self.notice, f"连接失败，{exc}", RED)
        finally:
            self.busy = False

    def update_arm(self) -> None:
        row = self.sample()
        self.last = time.monotonic()
        diagnostic = j4_diagnostic_allowed(self.folder, row)
        self.joints_ok = row["outside_model"] == [] or diagnostic
        if diagnostic:
            self.text.set(self.arm_status, "J4 超出模型范围，仅存诊断", GOLD)
        elif self.joints_ok:
            self.text.set(self.arm_status, "关节在模型范围内", GREEN)
        else:
            self.text.set(self.arm_status, "超限   " + "、".join(row["outside_model"]), RED)
        caption = "复核并采样   Enter" if diagnostic else "采集本组   Enter"
        self.text.set(self.snap, caption)
        if self.snap.cget("state") == "disabled":
            self.text.set(self.covers[self.snap], caption)
        self.snap.configure(bg=GOLD if diagnostic else GREEN)
        for i, label in enumerate(self.joints):
            out = f"J{i + 1}" in row["outside_model"]
            self.text.set(label, f"{row['state'][i]:+.2f}°", RED if out else TEXT)

    def tick(self):
        try:
            frame = self.read()
            det = board.detect_board(frame, self.k, self.d)
            self.found = det["found"]
            if self.found:
                self.text.set(self.vision, "五圆和 ID7 已识别", GREEN)
                self.text.set(self.tip, "托稳停 1～2 秒，按 S 采集。\n程序会复核画面和关节读数。")
            else:
                self.text.set(self.vision, "标定板识别不完整", GOLD)
                self.text.set(self.tip, hint(det.get("reason", "")))
            view = board.draw_detection(frame, det)
            view = cv2.resize(view, preview_size(self.video.winfo_width(), self.video.winfo_height()))
            self.photo = tk.PhotoImage(data=cv2.imencode(".ppm", view)[1].tobytes(), format="PPM")
            self.placeholder.place_forget()
            self.video.configure(image=self.photo)
        except Exception as exc:
            self.camera_error(exc)
            return
        if self.sample and time.monotonic() - self.last > 0.30:
            try:
                self.update_arm()
            except Exception as exc:
                self.drop_arm()
                self.text.set(self.notice, f"已暂停关节读取，{exc}", RED)
        ready = self.found and self.joints_ok and not self.busy and len(self.tools) < TOTAL
        if ready != (self.snap.cget("state") == "normal"):
            self.enable(self.snap, ready)
        self.win.after(20, self.tick)

    def checked_sample(self) -> dict:
        row = self.sample()
        if row["outside_model"] and not j4_diagnostic_allowed(self.folder, row):
            raise ValueError("关节超限  " + joint_status(row, self.fk.limits, outside_only=True))
        return row

    def capture(self) -> None:
        if self.busy or self.snap.cget("state") == "disabled" or time.monotonic() - self.last_save < 0.8:
            return
        self.busy = True
        self.enable(self.snap, False)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            previous = len(self.tools)
            result = self.save(
                self.folder, self.tools, self.read, self.checked_sample, self.intr, self.digest
            )
            self.status_progress()
            self.text.set(self.notice, result, GREEN if len(self.tools) > previous else GOLD)
            if len(self.tools) == TOTAL:
                self.drop_arm()
                self.text.set(self.link, "采集完成，按 Q 退出")
                self.enable(self.link, False)
        except ValueError as exc:
            self.text.set(self.notice, "未保存  " + hint(str(exc)), GOLD)
        except Exception as exc:
            self.drop_arm()
            self.text.set(self.notice, f"采集暂停，请检查记录和连接。{exc}", RED)
        finally:
            self.last_save = time.monotonic()
            self.busy = False


def run(*args) -> None:
    win = tk.Tk()
    try:
        panel = Panel(win, *args)
        with panel.camera, panel.arm:
            win.mainloop()
    finally:
        win.destroy()
