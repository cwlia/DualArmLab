"""Live tabletop distance checks. No robot connection or base-frame output."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

from . import core, visual
from .preview_text import PreviewText, preview_size

TARGETS = (
    ("中部偏左", 182, 248),
    ("左上", 191, 141),
    ("右上", 448, 157),
    ("左下", 158, 366),
    ("右下", 466, 363),
)
RADIUS = 44
COUNT = 12
BLOCK = "#39e3ca"
RIM = "#62b8ff"
GOLD = "#ffca64"
BG = "#0d1726"
PANEL = "#18273b"
TEXT = "#f3f6ff"
MUTED = "#b2c3d7"


def load_pose(folder: Path, setup: dict, digest: str) -> dict:
    pose = core.read_yaml(folder / "top_to_board.yaml")
    visual.need(
        pose["setup_id"] == setup["setup_id"]
        and pose["K_sha256"] == digest
        and pose.get("status") == "board_pose_only_not_robot_base"
        and pose["units"] == "mm"
        and pose["camera_role"] == "top"
        and setup["image_size"] == [640, 480]
        and core.digest(folder / pose["source_image"]) == pose["source_hash"],
        "请核对本轮主摄、内参、640×480 模式和板位参考图",
    )
    if "projection_image" in pose:
        visual.need(
            core.digest(folder / pose["projection_image"]) == pose["projection_hash"], "投影复核图已更改"
        )
    return pose


def find_rim(gray: np.ndarray, guide: np.ndarray, detector) -> np.ndarray | None:
    """Refit the straight parts of the fixed rounded lip. Never reuse an old detection."""
    detected = detector.detect(gray)[0]
    if detected is None:
        return None
    segments = detected.reshape(-1, 2, 2)
    d = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(d, axis=1)
    lines = []
    for a, b in zip(guide, np.roll(guide, -1, axis=0), strict=True):
        w = np.linalg.norm(b - a)
        axis = (b - a) / w
        normal = np.array([-axis[1], axis[0]])
        valid = (
            (lengths > 17)
            & (np.abs(d @ axis) > lengths * 0.997)
            & (np.abs((segments.mean(axis=1) - (a + b) / 2) @ axis) < w * 0.45)
            & (np.abs((segments - a) @ normal).max(axis=1) < 2.7)
        )
        if lengths[valid].sum() < max(28, w * 0.22):
            return None
        pts = np.concatenate(
            [np.linspace(p, q, int(n)) for (p, q), n in zip(segments[valid], lengths[valid], strict=True)]
        )
        dx, dy, x, y = cv.fitLine(np.float32(pts), cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append([-dy, dx, dy * x - dx * y])
    corners = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(abs(corners[:, 2])) < 0.3:
        return None
    quad = corners[:, :2] / corners[:, 2, None]
    if np.linalg.norm(quad - guide, axis=1).max() > 7 or not cv.isContourConvex(np.float32(quad)):
        return None
    return quad


def blocks(gray: np.ndarray, rim: np.ndarray) -> list[np.ndarray]:
    """Group convex top faces across intensity thresholds, excluding the entire tray."""
    gray = cv.medianBlur(gray, 3)
    found = _faces(gray, rim, repair=False)
    return found if found else _faces(gray, rim, repair=True)


def _faces(gray: np.ndarray, rim: np.ndarray, *, repair: bool) -> list[np.ndarray]:
    groups = []
    thresholds = (57, 59, 61, 63, 65) if repair else (32, 35, 38, 42, 45, 50, 55, 62)
    for threshold in thresholds:
        contours, _ = cv.findContours(
            (gray < threshold).astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            if not 240 <= cv.contourArea(contour) <= 950:
                continue
            # A highlight can cut a narrow notch across an otherwise dark top face.
            shape = cv.convexHull(contour) if repair else contour
            if repair and cv.contourArea(contour) < 0.72 * cv.contourArea(shape):
                continue
            p = cv.approxPolyDP(shape, 2.8 if repair else 1.8, True).reshape(-1, 2)
            if len(p) != 4 or not cv.isContourConvex(p) or (p < 2).any() or (p >= [638, 478]).any():
                continue
            center = p.mean(axis=0)
            if cv.pointPolygonTest(np.float32(rim), tuple(center), True) >= -14:
                continue
            edges = np.roll(p, 1, axis=0) - p
            sizes = np.linalg.norm(edges, axis=1)
            unit = edges / sizes[:, None]
            if (
                sizes.min() < 14
                or sizes.max() > 34
                or sizes.max() > 1.45 * sizes.min()
                or (np.abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1)).max() > 0.36)
            ):
                continue
            for group in groups:
                if np.linalg.norm(group[0].mean(axis=0) - center) < 5:
                    aligned = min(
                        (np.roll(p, j, axis=0) for j in range(4)),
                        key=lambda candidate: np.linalg.norm(candidate - group[0]),
                    )
                    group.append(aligned)
                    break
            else:
                groups.append([p])
    return [np.median(g, axis=0) for g in groups if len(g) >= 2]


def measure(quad: np.ndarray, intr: dict, pose: dict, height: float) -> np.ndarray:
    uv = visual.corner_center(quad, intr)
    return np.r_[uv, visual.ray(uv, intr, pose, height)]


def spread(samples: np.ndarray) -> float:
    xy = samples[..., 2:4]
    return float(np.linalg.norm(xy[:, None] - xy[None, :], axis=-1).max())


def distances(sample: np.ndarray) -> tuple[float, float]:
    delta = sample[0, 2:] - sample[1, 2:]
    return float(np.linalg.norm(delta[:2])), float(np.linalg.norm(delta))


def analyze(frame: np.ndarray, guide: np.ndarray, detector, intr: dict, pose: dict):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    rim = find_rim(gray, guide, detector)
    if rim is None:
        return None, [], None
    candidates = blocks(gray, rim)
    box = measure(rim, intr, pose, 42.0)
    cube = measure(candidates[0], intr, pose, 20.0) if len(candidates) == 1 else None
    return rim, candidates, (cube, box)


class Monitor:
    def __init__(self, win, read, folder: Path, intr: dict, pose: dict, guide: np.ndarray | None):
        import tkinter as tk

        self.win, self.read, self.intr, self.pose = win, read, intr, pose
        self.guide = guide
        self.directory = folder / "物体采图" / ("多位置验证-" + core.stamp())
        self.meta = {
            "frame": "board_Q03",
            "unit": "mm",
            "mode": "relative_distance_only",
            "allowed_for_motion": False,
            "heights_assumed_mm": {"cube": 20, "rim": 42},
            "setup_id": pose["setup_id"],
            "K_sha256": pose["K_sha256"],
            "pose_sha256": core.digest(folder / "top_to_board.yaml"),
        }
        self.buf = deque(maxlen=COUNT)
        self.records = []
        self.clicked = []
        self.detector = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
        self.last = 0.0
        self.printed = False
        self.frozen = None
        win.title("DualArmLab   ·   C01   |   主摄多位置验证")
        win.configure(bg=BG)
        win.protocol("WM_DELETE_WINDOW", win.quit)
        win.grid_columnconfigure(0, weight=1)
        win.grid_rowconfigure(1, weight=1)
        win.minsize(840, 530)
        pixels = max(12, min(25, win.winfo_screenwidth() // 80, win.winfo_screenheight() // 52))
        win.geometry(f"{70 * pixels}x{max(530, 42 * pixels)}")
        self.text = PreviewText(win, pixels)
        self.w, self.h, self.scale = 640, 480, 1.0

        def label(parent, text="", size=11, color=TEXT, bold=False, bg=BG):
            widget = tk.Label(
                parent,
                text=text,
                bg=bg,
                fg=color,
                anchor="w",
                justify="left",
                bd=0,
                padx=0,
                pady=0,
            )
            self.text.style(widget, size, bold)
            return widget

        def button(parent, text, command, bg=PANEL):
            widget = tk.Button(
                parent,
                text=text,
                fg=TEXT,
                bg=bg,
                activebackground="#2d5677",
                activeforeground=TEXT,
                relief="flat",
                bd=6,
                padx=5,
                pady=1,
                highlightbackground=BG,
                command=command,
            )
            self.text.style(widget, 11, True)
            return widget

        label(win, "C01    /    主摄多位置验证      ·      640 × 480", 14, TEXT, True).grid(
            row=0, column=0, sticky="w", padx=16, pady=9
        )
        label(win, "仅视觉测量    ·    未验收    ·    不控制机械臂", 11, GOLD).grid(
            row=0, column=1, sticky="w"
        )
        # Center the canvas itself so the letterbox margins never receive camera clicks.
        self.viewport = tk.Frame(win, bg="#080e18")
        self.viewport.grid(row=1, column=0, padx=(16, 12), sticky="nsew")
        self.canvas = tk.Canvas(self.viewport, bg=PANEL, bd=0, highlightthickness=0)
        self.canvas.place(relx=0.5, rely=0.5, anchor="center", width=self.w, height=self.h)
        self.canvas.bind("<Button-1>", self.click)
        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        self.target = label(self.canvas, "", 11, GOLD, True)
        self.side = tk.Frame(win, bg=PANEL, width=22 * pixels + 24, padx=12, pady=8)
        self.side.grid(row=1, column=1, padx=(0, 16), sticky="nsew")
        self.side.pack_propagate(False)

        def section(text="", size=11, color=TEXT, bold=False):
            widget = label(self.side, text, size, color, bold, PANEL)
            widget.pack(fill="x", pady=1)
            return widget

        self.title = section("", 14, GOLD, True)
        section("水平中心距    /    mm", 11, MUTED)
        self.distance = section("—", 25, TEXT, True)
        self.detail = section("等待两处中心", 10, MUTED)
        self.cube = section("", 11, BLOCK, True)
        self.box = section("", 11, RIM, True)
        section("Q03 参考坐标   ·   高度预设   ·   位姿待复核", 10, MUTED)
        table = tk.Frame(self.side, bg=PANEL)
        table.pack(fill="x", pady=5)
        columns = (("点位", 6), ("视觉", 5), ("尺量", 5), ("绝对差/mm", 6))
        for col, (title, weight) in enumerate(columns):
            table.grid_columnconfigure(col, weight=weight, uniform="data")
            label(table, title, 10, TEXT, True, PANEL).grid(row=0, column=col, sticky="ew", pady=2)
        self.rows = []
        for i in range(len(TARGETS)):
            cells = []
            for col in range(len(columns)):
                cell = label(table, "", 10, MUTED, False, PANEL)
                cell.grid(row=i + 1, column=col, sticky="ew", pady=1)
                cell.configure(cursor="hand2")
                cell.bind("<Button-1>", lambda _, j=i: self.reference(j))
                cells.append(cell)
            self.rows.append(cells)
        self.result = section("", 10, GOLD)
        section("点击已保存的行，补填水平尺量值", 10, MUTED)
        self.hint = label(win, "准备主摄…", 12, GOLD, True)
        self.hint.grid(row=2, column=0, columnspan=2, sticky="w", padx=16, pady=6)
        controls = tk.Frame(win, bg=BG)
        controls.grid(row=3, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 12))
        self.save_button = button(controls, "保存本点   S", self.save, "#007765")
        self.save_button.pack(side="left")
        # Tk stipples disabled images, making small Chinese characters illegible.
        self.inactive = label(self.save_button, self.save_button.cget("text"), 11, MUTED, True, PANEL)
        self.inactive.configure(anchor="center")
        self._set_ready(False)
        for title, cmd in [
            ("填上次尺量   M", lambda: self.reference(len(self.records) - 1)),
            ("重采上一点   U", self.undo),
            ("重选盒口   B", self.select),
            ("退出   Q", win.quit),
        ]:
            button(controls, title, cmd).pack(side="left", padx=(7, 0))
        for key, cmd in [
            ("s", self.save),
            ("Return", self.save),
            ("m", lambda: self.reference(len(self.records) - 1)),
            ("u", self.undo),
            ("b", self.select),
            ("q", win.quit),
            ("Escape", win.quit),
        ]:
            win.bind("<Key-" + key + ">", lambda _, fn=cmd: fn())
        win.bind("<Configure>", self.resize)
        self.refresh()
        print("本次保存目录", self.directory, flush=True)

    def resize(self, event) -> None:
        if event.widget is self.win:
            pixels = max(12, min(30, event.width // 70, event.height // 42))
            if pixels != self.text.pixels:
                self.side.configure(width=22 * pixels + 24)
                self.text.resize(pixels)

    def refresh(self) -> None:
        n = len(self.records)
        self.text.set(self.title, f"{n + 1} / 5    {TARGETS[n][0]}" if n < 5 else "已保存 5 / 5  ·  核对尺量")
        errors = []
        for i, (name, _, _) in enumerate(TARGETS):
            if i >= n:
                values = ("当前" if i == n else "待采", "", "")
                color = GOLD if i == n else MUTED
            else:
                r = self.records[i]
                err = r.get("abs_error_mm")
                values = (
                    f"{r['xy_mm']:.1f}",
                    "待填" if err is None else f"{r['reference_mm']:.1f}",
                    "" if err is None else f"{err:.1f}",
                )
                color = GOLD if err is not None and err > 5 else TEXT
                if err is not None:
                    errors.append(err)
            for cell, value in zip(self.rows[i], (f"{i + 1}  {name}", *values), strict=True):
                self.text.set(cell, value, color)
        msg = f"已尺量 {len(errors)}/5"
        if errors:
            msg += f"    最大差 {max(errors):.1f} mm"
        self.text.set(self.result, msg)

    def persist(self, records: list) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.directory / ".summary.tmp"
        tmp.write_text(
            json.dumps({**self.meta, "points": records}, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp.replace(self.directory / "summary.json")
        self.records = records
        self.refresh()

    def reference(self, i: int) -> None:
        import tkinter as tk
        from tkinter import simpledialog

        if not 0 <= i < len(self.records):
            return
        r = self.records[i]
        pixels = self.text.pixels

        class DistanceDialog(simpledialog.Dialog):
            def body(self, master: tk.Frame) -> tk.Entry:
                self.text = PreviewText(master, pixels)
                prompt = (
                    r["region"]
                    + "  ·  两中心在桌面投影的水平间距（mm）\n请保持尺子水平，不量斜距。没有读数请取消。"
                )
                self.prompt = tk.Label(master, text=prompt, justify="left", fg=TEXT, bg=BG, padx=12, pady=8)
                self.text.style(self.prompt, 11, False)
                self.prompt.pack(fill="x")
                self.entry = tk.Entry(master, font=("Sans", -pixels))
                self.entry.pack(fill="x", pady=6)
                if r.get("reference_mm") is not None:
                    self.entry.insert(0, str(r["reference_mm"]))
                    self.entry.select_range(0, "end")
                return self.entry

            def validate(self) -> bool:
                try:
                    value = float(self.entry.get())
                except ValueError:
                    value = None
                if value is None or not 0.1 <= value <= 2000:
                    self.text.set(self.prompt, "请填写 0.1 到 2000 之间的水平距离（mm）", GOLD)
                    return False
                self.result = value
                return True

        ref = DistanceDialog(self.win, "录入独立尺量").result
        if ref is not None:
            records = self.records.copy()
            records[i] = dict(r, reference_mm=ref, abs_error_mm=abs(ref - r["xy_mm"]))
            self.persist(records)
        self.reset()

    def _set_ready(self, ready: bool) -> None:
        self.ready = ready
        self.save_button.config(state="normal" if ready else "disabled")
        if ready:
            self.inactive.place_forget()
        else:
            self.inactive.place(relwidth=1, relheight=1, bordermode="outside")

    def reset(self) -> None:
        self.buf.clear()
        if self.ready:
            self._set_ready(False)

    def undo(self) -> None:
        if self.records:
            self.persist(self.records[:-1])
        self.reset()

    def save(self) -> None:
        if not self.ready or time.monotonic() - self.last > 0.65 or len(self.records) >= 5:
            self.win.bell()
            return
        samples = np.stack([x[0] for x in self.buf])
        med = np.median(samples, axis=0)
        xy, slant = distances(med)
        index = len(self.records)
        stem = f"P{index + 1:02d}-" + core.stamp()
        self.directory.mkdir(parents=True, exist_ok=True)
        closest = int(np.argmin(np.linalg.norm(samples[:, :, :2] - med[:, :2], axis=(1, 2))))
        visual.need(cv.imwrite(str(self.directory / (stem + ".png")), self.buf[closest][1]), "原图保存失败")
        record = {
            "region": TARGETS[index][0],
            "image": stem + ".png",
            "cube_uv_xyz": med[0].tolist(),
            "rim_uv_xyz": med[1].tolist(),
            "xy_mm": xy,
            "slant_mm": slant,
            "max_xy_spread_mm": spread(samples),
            "reference_mm": None,
            "abs_error_mm": None,
            "frames_cube_rim_uv_xyz": samples.tolist(),
            "rim_guide_px": self.guide.tolist(),
            "image_frame_index": closest,
        }
        core.write_yaml(self.directory / (stem + ".yaml"), record)
        self.persist([*self.records, record])
        print("已保存", stem, round(xy, 2), "mm", flush=True)
        self.reset()

    def select(self) -> None:
        self.reset()
        self.clicked = []
        self.guide = None

    def click(self, event) -> None:
        if self.guide is not None or self.frozen is None:
            return
        if not (0 <= event.x < self.w and 0 <= event.y < self.h):
            return
        self.clicked.append([event.x / self.scale, event.y / self.scale])
        if len(self.clicked) == 4:
            q = np.array(self.clicked)
            self.clicked = []
            if cv.isContourConvex(np.float32(q)) and cv.contourArea(np.float32(q)) > 2500:
                self.guide = q
                self.frozen = None

    def paint(self, frame: np.ndarray) -> None:
        import tkinter as tk

        size = preview_size(self.viewport.winfo_width(), self.viewport.winfo_height())
        if size != (self.w, self.h):
            self.w, self.h = size
            self.scale = self.w / 640
            self.canvas.place_configure(width=self.w, height=self.h)
        view = cv.resize(frame, (self.w, self.h), interpolation=cv.INTER_LINEAR)
        self.photo = tk.PhotoImage(
            master=self.canvas, data=cv.imencode(".ppm", view)[1].tobytes(), format="PPM"
        )
        self.canvas.itemconfig(self.image_id, image=self.photo)
        self.canvas.delete("overlay")

    def circle(self, uv, r: float, color: str, **opt) -> None:
        x, y = np.array(uv) * self.scale
        self.canvas.create_oval(x - r, y - r, x + r, y + r, outline=color, width=3, tags="overlay", **opt)

    def annotate(self, outline, value, label, name: str, color: str, h: int) -> None:
        if value is None:
            self.text.set(label, f"{name}    Z = {h} mm\n等待识别")
            return
        u, v, x, y, z = value
        self.text.set(label, f"{name}    X {x:.1f}    Y {y:.1f}    Z {z:.0f}\n像素    ({u:.1f},  {v:.1f})")
        self.canvas.create_polygon(
            *(outline * self.scale).ravel(), fill="", outline=color, width=2, tags="overlay"
        )
        self.circle((u, v), 5, color, fill=BG)

    def step(self, frame: np.ndarray) -> None:
        if self.guide is None and self.frozen is None:
            self.frozen = frame.copy()
        self.paint(frame if self.frozen is None else self.frozen)
        idx = len(self.records)
        goal = None
        if idx < 5 and self.guide is not None:
            _, x, y = TARGETS[idx]
            goal = np.array([x, y])
            self.circle(goal, RADIUS * self.scale, GOLD, dash=(9, 6))
            self.text.set(self.target, f" {idx + 1}   {TARGETS[idx][0]} ")
            self.target.place(x=x * self.scale, y=(y - RADIUS) * self.scale - 5, anchor="s")
        else:
            self.target.place_forget()
        rim, candidates, values = (
            (None, [], None)
            if self.guide is None
            else analyze(frame, self.guide, self.detector, self.intr, self.pose)
        )
        block, box = (None, None) if values is None else values
        if block is not None:
            self.canvas.create_line(
                *(block[:2] * self.scale),
                *(box[:2] * self.scale),
                width=2,
                dash=(6, 4),
                fill=BG,
                tags="overlay",
            )
            xy, slant = distances(np.array(values))
            self.text.set(self.distance, f"{xy:.1f}")
            self.text.set(self.detail, f"斜距 {slant:.1f} mm    ·    高差 22 mm")
            if not self.printed:
                print("双目标识别成功", np.round(values, 1).tolist(), "水平距离", round(xy, 1), flush=True)
                self.printed = True
        else:
            self.text.set(self.distance, "—")
            self.text.set(self.detail, "等待两处中心")
        self.annotate(rim, box, self.box, "盒口", RIM, 42)
        self.annotate(candidates[0] if block is not None else None, block, self.cube, "方块", BLOCK, 20)
        if self.guide is None:
            for pt in self.clicked:
                self.circle(pt, 5, GOLD, fill=BG)
            msg = f"画面已冻结    按顺时针点盒口四条直边的延长线交点，避开圆角    {len(self.clicked)}/4    ·    B 重选"
        elif rim is None:
            msg = "未识别到完整盒沿。请移开遮挡，或按 B 重新选四角。"
        elif idx == 5:
            msg = "五点已保存。点击各行补录尺量，按 Q 退出。仅核对相对距离，基座精度需独立验证。"
        elif self.records and np.linalg.norm(box[2:4] - np.array(self.records[0]["rim_uv_xyz"])[2:4]) > 3:
            msg = "盒口相对首点偏移超过 3 mm，请检查盒子和主摄是否移动。"
        elif block is None:
            msg = (
                "请只在盒外放一个黑色方块，顶面朝上，手离开画面。"
                if not candidates
                else "盒外出现多个候选，请移走其他深色物品。"
            )
        elif np.linalg.norm(block[:2] - goal) > RADIUS:
            msg = f"请将桌上方块移入黄色虚线圈    ·    {TARGETS[idx][0]}    ·    保持盒子和相机不动"
        else:
            now = time.monotonic()
            if now - self.last > 0.65:
                self.reset()
            self.last = now
            self.buf.append((np.array(values), frame.copy()))
            while len(self.buf) > 1 and spread(np.stack([p for p, _ in self.buf])) > 2.0:
                self.buf.popleft()
            ready = len(self.buf) == COUNT
            if self.ready != ready:
                self._set_ready(ready)
            if self.ready:
                msg = "已稳定 12 帧    ·    确认绿框贴合方块顶面、蓝框贴合盒口，手已移开，再按 S 保存"
            else:
                msg = f"保持静止    ·    稳定帧 {len(self.buf)} / {COUNT}"
            self.text.set(self.hint, msg, fg=BLOCK if self.ready else GOLD)
            return
        self.reset()
        self.text.set(self.hint, msg, fg=GOLD)

    def tick(self) -> None:
        try:
            self.step(self.read())
        except (ValueError, RuntimeError, cv.error, OSError) as exc:
            self.reset()
            self.canvas.delete("overlay")
            self.target.place_forget()
            self.canvas.itemconfig(self.image_id, image="")
            for widget in (self.distance, self.cube, self.box, self.detail):
                self.text.set(widget, "—")
            self.text.set(self.hint, f"采集已停，请退出并检查主摄。{exc}", fg=GOLD)
            print("采集停止", exc, flush=True)
            return
        self.win.after(35, self.tick)


def main() -> None:
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--rim", type=float, nargs=8, help="预选盒沿四角像素，沿边依次输入 u v")
    args = parser.parse_args()
    folder, setup, intr, digest = visual.calibration("top", args.round)
    pose = load_pose(folder, setup, digest)
    guide = None
    if args.rim:
        guide = core.numeric(args.rim, (8,)).reshape(4, 2)
        visual.corner_center(guide, intr)
    cv.setNumThreads(2)
    with visual.stream(setup, intr) as (read, ident):
        win = tk.Tk()
        try:
            monitor = Monitor(win, read, folder, intr, pose, guide)
            monitor.tick()
            print("主摄已启动", ident["selected_path"], monitor.hint.cget("text"), flush=True)
            win.mainloop()
        finally:
            win.destroy()


if __name__ == "__main__":
    main()
