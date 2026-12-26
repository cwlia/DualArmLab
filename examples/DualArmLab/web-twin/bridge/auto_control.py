"""Local pick session. Browser requests never contain executable commands or terminal input."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HOME = Path.home()
CONFIG = HOME / ".config/DualArmLab/auto.json"
LOGS = HOME / "dualarmlab-logs/pick-panel"
WORKER = Path(__file__).with_name("auto_worker.py")
IMAGES = ("top", "wrist", "selection")
TIMEOUT = 8.0
SLOT_SCANS = {f"scan_slots_{n}": n for n in range(1, 5)}
SLOT_PLACES = {f"place_slots_{n}": n for n in range(1, 5)}


def write(path: Path, data: dict | bytes) -> None:
    temp = path.with_suffix(".pending")
    temp.write_bytes(data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode())
    temp.replace(path)


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def recent(root: Path) -> list[dict]:
    entries = []
    for path in sorted(root.glob("*/panel.json"), reverse=True):
        record = read(path)
        if record:
            entries.append({"name": path.parent.name, "detail": record["detail"]})
        if len(entries) >= 10:
            break
    return entries


class AutoControl:
    """All calls serialized by the same lock as teleoperation. One directory per terminal."""

    def __init__(self, lab: Path, enabled: bool, logs: Path = LOGS):
        self.lab, self.enabled, self.logs = lab, enabled, logs
        self.child = None
        self.session = secrets.token_hex(12)
        self.revision = 0
        self.pending = None
        self.folder = None
        self.detail = "开启预览后检查双摄和卸力从臂"
        self.last = {}
        self.history = recent(logs)

    def active(self):
        if self.child is not None and self.child.poll() is not None:
            end = read(self.folder / "state.json")
            self.detail = (end.get("detail") if end.get("done") else None) or (
                "现场终端异常退出，请核对设备状态和卸力回执"
            )
            self.child = self.pending = None
            self.revision += 1
            self.history = recent(self.logs)
        return self.child is not None

    def image(self, name):
        if name not in IMAGES or not self.active():
            return None
        file = self.folder / (name + ".jpg")
        try:
            if name != "selection" and time.time() - file.stat().st_mtime > 2:
                return None
            return file.read_bytes()
        except OSError:
            return None

    def status(self, busy=False, *, heartbeat=False):
        data = dict(session=self.session, revision=self.revision, images={}, history=self.history,
                    folder=str(self.logs), phase="", can=[], state="idle", detail=self.detail)
        if not self.active():
            data.update(detail=self.detail, revision=self.revision, history=self.history)
            if busy:
                data.update(detail="请先结束遥操采集并确认卸力")
            elif not self.enabled or not CONFIG.is_file():
                data.update(detail="本机未配置自动抓取工位")
            else:
                data.update(can=["open", "open_slots"])
            return data
        root = self.folder
        if heartbeat:
            (root / "heartbeat").touch()
        info = read(root / "state.json")
        if self.pending is not None and (
            info.get("job") == self.pending or info.get("state") == "holding" or info.get("done")
        ):
            self.pending = None
        if self.pending is not None:
            info = {"state": "scanning", "detail": "请求已提交，正在检查本轮状态"}
        state = info.get("state", "starting")
        if (root / "stop").exists() and state not in ("holding", "error", "idle"):
            state = "stopping"
            info.update(detail="停止已请求，请查看现场终端。如仍上力请按提示托稳后卸力。")
        if info.get("history") != self.last.get("history"):
            self.history = recent(self.logs)
        self.last = info
        images = {}
        for key in IMAGES:
            path = root / (key + ".jpg")
            with contextlib.suppress(OSError):
                images[key] = (key == "selection" and state not in ("starting", "scanning")
                               or key != "selection" and time.time() - path.stat().st_mtime < 2) and path.is_file()
        data.update(state=state, detail=info.get("detail", "正在打开现场终端和双摄"),
                    phase=info.get("phase", ""), images=images, history=self.history,
                    folder=info.get("folder") or str(self.logs))
        if not info.get("done"):
            if state in ("ready", "error", "preview"):
                data["can"] = ["scan", "close", *SLOT_SCANS]
                if state == "ready" and images.get("selection") and images.get("top") and images.get("wrist"):
                    modes = info.get("modes", [])
                    if modes in (["hover"], ["hover", "place"]) or any(modes == [m] for m in SLOT_PLACES):
                        data["can"] += modes
            elif state in ("starting", "scanning", "confirm", "running"):
                data["can"] = ["stop"]
        return data

    def request(self, action, session, revision, busy):
        data = self.status(busy)
        if session != self.session or (action != "stop" and revision != self.revision):
            raise ValueError("页面状态已变化，请重新核对本轮预览")
        if action == "stop" and self.active() and data["state"] == "stopping":
            return data
        if action not in data["can"]:
            raise ValueError("当前状态不允许此操作，请查看现场终端")
        if action in ("open", "open_slots"):
            self.runtime = tempfile.TemporaryDirectory(prefix="dualarm-pick-")
            self.folder = Path(self.runtime.name)
            self.session = secrets.token_hex(12)
            (self.folder / "heartbeat").touch()
            if action == "open_slots":
                (self.folder / "manual_scan").touch()
            self.child = subprocess.Popen(
                ["gnome-terminal", "--wait", "--title=DualArmLab · 自动抓取 · 现场确认", "--",
                 sys.executable, "-B", "-u", str(WORKER), str(self.folder)],
                cwd=self.lab, stdin=subprocess.DEVNULL,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                     "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"},
            )
        elif action in ("stop", "close"):
            (self.folder / "stop").touch()
        else:
            self.pending = secrets.token_hex(12)
            write(self.folder / "command.json", {"action": action, "job": self.pending})
        self.revision += 1
        return self.status(busy, heartbeat=True)

    def shutdown(self):
        if self.active():
            with contextlib.suppress(OSError):
                (self.folder / "stop").touch()
