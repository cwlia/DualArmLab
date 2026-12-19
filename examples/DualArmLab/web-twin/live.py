"""Serve local joint feedback and simulation ranges.

界面使用说明
1. 在 web-twin 目录运行 python3 live.py，浏览器打开 http://127.0.0.1:8765/。
   只用手动仿真和历史回放时，可直接双击 DualArmLab.html。
2. 手动仿真：拖动 J1–J6 滑块。取消“从臂跟随主臂”可单独选臂；“初始姿态”复位双臂。
   点“开始仿真记录”，操作后点“停止仿真记录”，再点“导出 CSV”。刷新前请导出，采集中不能换模式。
3. 实机同步：已有 DualArmLab 遥操程序输出日志时，点“实机同步”查看两臂实测值。
   等待表示还没有新数据；超时会保留最后姿态。页面只读，退出同步不会停止真实机械臂。
4. 历史回放：点“历史回放”查看内置示例，或“导入记录”载入本页导出的文件。
   点“播放”或拖动时间条，可调倍速。导入双臂 robot.csv 前先选择度数或旧版归一化。
5. 黑色为主臂，白色为从臂。J1–J5 显示度数，J6 为开度百分比，0% 表示闭合。
   左上角可切换自由、全局、从臂腕部和俯视视角。“复位视角”只改变镜头。
"""

import argparse
import contextlib
import json
import math
import os
import re
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("DualArmLab.html")
LOGS = Path.home() / "dualarmlab-logs" / "teleop"


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CONFIG = PAGE.parent.parent.parent.parent / "configs/DualArmLab/so101.yaml"


def calibration_spans(config: Path = CONFIG) -> list[int] | None:
    """Read both SO-101 profiles or neither. Only send numeric spans, never IDs or encoder offsets."""
    try:
        import yaml
    except ImportError:
        return None

    hf = Path(os.getenv("HF_HOME", Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
    home = Path(os.getenv("HF_LEROBOT_HOME", hf / "lerobot"))
    root = Path(os.getenv("HF_LEROBOT_CALIBRATION", home / "calibration")).expanduser()
    spans = []
    try:
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        for key, role, folder in (
            ("teleop", "so101_leader", "teleoperators/so_leader"),
            ("robot", "so101_follower", "robots/so_follower"),
        ):
            arm = settings[key]
            if (
                arm["type"] != role
                or arm["use_degrees"] is not True
                or not re.fullmatch(r"[\w-]+", arm["id"])
            ):
                return None
            directory = Path(arm.get("calibration_dir") or root / folder).expanduser()
            data = json.loads((directory / (arm["id"] + ".json")).read_text(encoding="utf-8"))
            for index, name in enumerate(JOINTS, 1):
                joint = data[name]
                lo, hi = joint["range_min"], joint["range_max"]
                if (
                    type(joint["id"]) is not int
                    or type(joint["drive_mode"]) is not int
                    or joint["id"] != index
                    or joint["drive_mode"] != 0
                    or type(lo) is not int
                    or type(hi) is not int
                    or not 0 <= lo < hi <= 4095
                ):
                    return None
                spans.append(hi - lo)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        return None
    return spans


def page_html() -> str:
    """Inject validated spans at runtime without embedding personal data into build artifacts."""
    spans = calibration_spans()
    attr = f"data-spans='{json.dumps(spans)}' " if spans else ""
    return PAGE.read_text(encoding="utf-8").replace("<html ", f"<html data-live {attr}", 1)


def snapshot(path: Path) -> dict:
    """Return the last complete log event as measured feedback or a status."""
    # Read a bounded tail even when attaching halfway through a long session.
    with path.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, 2) - 65536))
        lines = stream.read().split(b"\n")
    if len(lines) < 2:
        return {"state": "waiting"}
    row = json.loads(lines[-2])
    if row["event"] == "stop":
        return {"state": "stopped"}
    if row["event"] != "frame":
        return {"state": "waiting"}
    stamp = datetime.fromisoformat(row["time"]).timestamp()
    if not -0.1 <= time.time() - stamp <= 0.5:
        return {"state": "stale"}
    joints = [row[arm][f"J{i}"] for arm in ("leader", "follower") for i in range(1, 7)]
    if not all(type(v) in (int, float) and math.isfinite(v) and abs(v) <= 360 for v in joints):
        return {"state": "invalid"}
    return {"state": "live", "joints": joints, "time": stamp}


def events(directory: Path):
    """Follow the newest log without opening a serial port."""
    path = None
    scan = 0
    last = None
    heartbeat = 0
    while True:
        now = time.monotonic()
        try:
            if now >= scan:
                path = max(directory.glob("teleop_*.jsonl"), default=None)
                scan = now + 0.25
            data = snapshot(path) if path else {"state": "waiting"}
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            data = {"state": "invalid"}
        if data != last or now >= heartbeat:
            yield json.dumps(data, allow_nan=False).encode()
            last = data
            heartbeat = now + 1
        time.sleep(0.008 if data["state"] == "live" else 0.05)


class Viewer(BaseHTTPRequestHandler):
    """Serve the local simulation page and a read-only event stream."""

    def do_GET(self) -> None:
        """Reject non-local origins before reading any local data."""
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", f"http://{host}") != f"http://{host}"
        ):
            self.send_error(403)
            return
        if self.path not in ("/", "/feedback"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header(
            "Content-Type", "text/html; charset=utf-8" if self.path == "/" else "text/event-stream"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.end_headers()
        try:
            if self.path == "/":
                self.wfile.write(page_html().encode())
                return
            self.connection.settimeout(2)
            for data in events(self.server.logs):
                self.wfile.write(b"data: " + data + b"\n\n")
        except OSError:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.logs = args.logs
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
