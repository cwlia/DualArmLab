"""Local control surface for DualArmLab's existing video --teleop command."""

import argparse
import contextlib
import fcntl
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

from auto_control import AutoControl
from auto_server import AutoRoutes, link_panel
from recordings import Recordings, send_video
from terminal import Terminal

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
LAB = TWIN.parents[2]
PYTHON = Path(sys.executable)
ARGS = [str(PYTHON), "scripts/DualArmLab/so101.py", "video", "--teleop"]
PROMPT = "在本终端输入 y 并回车，启动真机遥操（对齐后立即上力跟随）。其他输入结束录像 >"
sys.path.insert(0, str(TWIN))
import live  # noqa: E402


def capture_args(value: str | None) -> list[str]:
    """只允许固定的采集入口和布局字段，不接收路径、任意参数或命令。"""
    if value is None:
        return ARGS
    fields = value.split(",")
    if len(fields) != 6:
        raise ValueError("请刷新后重新确认抓取设置")
    split, cube, box, batch, config, calibration = fields
    if (
        split not in ("pilot", "train", "val")
        or cube not in ("P1", "P2", "P3", "P4", "P5")
        or box not in ("B1", "B2", "B3")
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", tag) for tag in (batch, config, calibration))
    ):
        raise ValueError("请核对抓取布局和批次、配置、标定编号")
    return [
        *ARGS[:2], "record", "collect", "--split", split, "--cube", cube, "--box", box,
        "--batch-id", batch, "--config-id", config, "--calibration-id", calibration,
    ]


class PickSettings:
    """本机保存上次确认的参数。桥接端口重启后变化，不能靠浏览器按端口保存。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / ".pick-settings.json"
        self.last = None
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(saved, str):
                capture_args(saved)
                self.last = saved
        except (OSError, ValueError):
            # 没有可复用的配置时，面板会重新要求确认。
            pass

    def prepare(self, value: str | None) -> list[str]:
        if value is None:
            return ARGS
        # 先用同一套白名单校验，禁止从页面指定任意批次目录。
        capture_args(value)
        split, cube, box, mode, config, calibration = value.split(",")
        if mode not in ("auto", "new"):
            raise ValueError("采集面板已更新，请刷新后重试")
        batch = None
        if self.last and mode == "auto":
            old_split, _, _, previous, old_config, old_cal = self.last.split(",")
            if (split, config, calibration) == (old_split, old_config, old_cal):
                folder = self.root / previous
                if not any((folder / name).exists() for name in ("manifest.json", "dataset_raw")):
                    batch = previous
        if not batch:
            prefix = {"pilot": "BPilot", "train": "BTrain", "val": "BVal"}[split]
            batch = prefix + time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        selected = ",".join((split, cube, box, batch, config, calibration))
        command = capture_args(selected)
        if selected != self.last:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(selected) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            self.last = selected
        return command


class Bridge(AutoRoutes, live.Viewer):
    """Serve capture controls alongside the read-only viewer."""

    def summary(self) -> dict:
        """Read terminal state and recording details under the same lock."""
        term = self.server.terminal
        with term.lock:
            data = term.state()
            data["auto_active"] = self.server.auto.active()
            data["pick_available"] = self.server.pick_available
            if self.server.pick_available:
                data["pick_settings"] = self.server.pick_settings.last
                data["command"] = "python " + " ".join(term.argv[1:])
            data["clip"] = self.server.recordings.current(term.prefix)
            return data

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        """Serve the viewer, live stream, capture status or recordings."""
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/auto" or self.path.startswith("/auto/"):
            return self.auto_get()
        if self.path == "/feedback":
            return super().do_GET()
        if self.path == "/":
            self.server.seen = time.monotonic()
            return self.reply(self.server.page, "text/html")
        if self.path == "/status" and self.headers.get("X-Bridge") != self.server.key:
            return self.reply({"error": "采集页面已更新，请刷新当前网页。"}, status=403)
        if self.path == "/status":
            self.server.seen = time.monotonic()
            term = self.server.terminal
            with term.lock:
                if self.headers.get("X-Run") == str(term.run_id):
                    term.heartbeat()
                state = self.summary()
            return self.reply(state)
        if self.path == "/recordings" and self.headers.get("X-Bridge") == self.server.key:
            try:
                return self.reply({"clips": self.server.recordings.inventory()})
            except (ValueError, OSError) as exc:
                return self.reply({"error": str(exc)}, status=409)
        parts = self.path.split("/")
        if len(parts) == 5 and parts[1] in ("video", "preview") and parts[2] == self.server.key:
            try:
                file = self.server.recordings.open_video(parts[3], parts[4])
            except (ValueError, OSError):
                return self.send_error(404)
            with file, contextlib.suppress(OSError):
                send_video(self, file, parts[1] == "preview")
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        """Dispatch a capture command after authenticating the page and run."""
        if not self.allowed() or self.headers.get("X-Bridge") != self.server.key:
            return self.send_error(403)
        if self.path.startswith("/auto/"):
            return self.auto_post()
        if self.path not in ("/start", "/stop", "/confirm", "/turn5", "/discard", "/restore"):
            return self.send_error(404)
        term = self.server.terminal
        try:
            with term.lock:
                run = int(self.headers.get("X-Run", "-1"))
                token = self.headers.get("X-Start-Id")
                if self.path == "/stop" and token:
                    term.cancel_start(run, token)
                elif run != term.run_id:
                    raise ValueError("界面状态已更新，请重试。")
                elif self.path == "/start":
                    if self.server.auto.active():
                        raise ValueError("请先在自动抓取页结束任务并关闭预览")
                    if term.child is not None:
                        raise ValueError("本轮采集尚未结束")
                    if self.server.pick_available:
                        term.argv = self.server.pick_settings.prepare(self.headers.get("X-Pick"))
                    elif "X-Pick" in self.headers:
                        raise ValueError("当前终端不支持抓取专项")
                    term.start(token)
                elif self.path in ("/discard", "/restore"):
                    if term.child is not None:
                        raise ValueError("采集中不能移动录像。")
                    self.server.recordings.move(self.headers.get("X-Clip", ""), self.path == "/restore")
                else:
                    term.send(self.path[1:], run)
                state = self.summary()
            self.reply(state)
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            self.reply({"error": str(exc)}, status=409)

    def log_message(self, *args: object) -> None:
        """Keep request paths out of the console."""
        pass


def make_server(
    port: int, terminal: Terminal, video_root: Path = Path.home() / "dualarmlab-videos"
) -> ThreadingHTTPServer:
    """Build the local page with the current calibration and capture panel."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Bridge)
    server.logs = live.LOGS
    server.recordings = Recordings(video_root)
    server.key = secrets.token_hex(24)
    server.terminal = terminal
    server.pick_available = terminal.argv == ARGS
    if server.pick_available:
        server.pick_settings = PickSettings(Path.home() / "dualarmlab-data")
    server.seen = time.monotonic()
    server.auto = AutoControl(LAB, server.pick_available)
    server.auto_page = (HERE / "auto.html").read_text().replace("__KEY__", server.key).encode()
    page = live.page_html()
    panel = (HERE / "panel.html").read_text().replace("__KEY__", server.key)
    panel = panel.replace("<!-- REVIEW -->", (HERE / "review.html").read_text())
    panel = panel.replace("// REVIEW_JS", (HERE / "review.js").read_text())
    if "</aside>" not in page or "id=live" not in page:
        server.server_close()
        raise RuntimeError("找不到 DualArmLab 的实机同步面板。")
    page = page.replace("id=live>实机同步", "id=live>实机采集", 1)
    if server.pick_available:
        page = link_panel(page)
    server.page = page.replace("</aside>", panel + "</aside>", 1).encode()
    return server


def open_browser(port: int, *, live_mode: bool = False) -> None:
    """Open the capture page in a desktop browser."""
    url = f"http://127.0.0.1:{port}/" + ("#live" if live_mode else "")
    print(url, flush=True)
    if browser := shutil.which("firefox"):
        subprocess.Popen([browser, url])
    else:
        webbrowser.open(url)


def install_launcher() -> None:
    """Generate a desktop entry using the current checkout and environment."""
    directory = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "applications"
    directory.mkdir(parents=True, exist_ok=True)
    desktop = directory / "DualArmLab-Capture.desktop"
    paths = [str(PYTHON), str(HERE / "bridge.py"), str(HERE / "bridge.svg")]
    if any(c in path for path in paths for c in ('"', "\\", "\n", "\r", "$", "`", "%")):
        raise ValueError("请将项目和 Python 环境放在不含特殊字符的目录下。")
    desktop.write_text(
        "[Desktop Entry]\nType=Application\nName=DualArmLab 实机采集\n"
        f'Exec="{PYTHON}" -B "{HERE / "bridge.py"}"\n'
        f"Icon={HERE / 'bridge.svg'}\nTerminal=false\nCategories=Science;\n",
        encoding="utf-8",
    )
    print(f"已安装应用菜单入口 {desktop}")


def main() -> None:
    """Run a single local capture server or install the launcher."""
    parser = argparse.ArgumentParser(description="启动本机 MuJoCo 联合采集界面")
    parser.add_argument("--install", action="store_true", help="仅生成当前用户的桌面应用菜单入口")
    parser.add_argument("--live", action="store_true", help="打开实机采集页，不自动录像或启动遥操")
    args = parser.parse_args()
    if args.install:
        install_launcher()
        return
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", Path.home() / ".cache"))
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (runtime / "dualarmlab-web-bridge.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            open_browser(int(lock.read()), live_mode=args.live)
            return
        term = Terminal(ARGS, LAB, PROMPT)
        with make_server(0, term) as server:
            lock.seek(0)
            lock.truncate()
            lock.write(str(server.server_port))
            lock.flush()
            open_browser(server.server_port, live_mode=args.live)
            exiting = False

            def request_exit(signum, frame):
                nonlocal exiting
                exiting = True

            server.timeout = 0.1
            with contextlib.ExitStack() as cleanup:
                for sig in (signal.SIGHUP, signal.SIGTERM):
                    cleanup.callback(signal.signal, sig, signal.signal(sig, request_exit))
                cleanup.callback(term.shutdown)
                cleanup.callback(server.auto.shutdown)
                while not exiting:
                    with term.lock:
                        if not (term.state()["active"] or server.auto.active() or time.monotonic() - server.seen < 120):
                            break
                    try:
                        server.handle_request()
                    except KeyboardInterrupt:
                        exiting = True


if __name__ == "__main__":
    main()
