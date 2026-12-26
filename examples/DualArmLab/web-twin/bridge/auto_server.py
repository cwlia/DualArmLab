"""Serve the local twin with a separate, operator-confirmed pick page."""

import contextlib
import json
import secrets
import sys
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from auto_control import AutoControl

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
LAB = TWIN.parents[2]
sys.path.insert(0, str(TWIN))
import live  # noqa: E402


def link_panel(page):
    return page.replace(
        '<div class=tab>',
        '<a id="autoPick" href="/auto" style="display:flex;justify-content:space-between;'
        'align-items:center;padding:11px 14px;color:white;background:#08796a;border-radius:8px;'
        'font-size:14px;font-weight:600;text-decoration:none">自动抓取<span>单块取放　→</span></a>'
        '<div class=tab>', 1,
    )


class AutoRoutes:
    def allowed(self) -> bool:
        """Check local origin and fetch metadata."""
        host = f"127.0.0.1:{self.server.server_port}"
        origin = f"http://{host}"
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", origin if self.command == "GET" else "") == origin
            and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
        )

    def reply(self, data: dict | bytes, mime: str = "application/json", status: int = 200) -> None:
        """Send a non-cacheable local response."""
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(data)

    def auto_get(self):
        if self.path == "/auto":
            self.server.seen = time.monotonic()
            return self.reply(self.server.auto_page, "text/html")
        if self.path.startswith("/auto/"):
            if self.headers.get("X-Bridge") != self.server.key:
                return self.send_error(403)
            term = self.server.terminal
            with term.lock:
                if self.path == "/auto/status":
                    self.server.seen = time.monotonic()
                    data = self.server.auto.status(term.child is not None, heartbeat=True)
                    mime = "application/json"
                elif self.path.startswith("/auto/image/"):
                    data = self.server.auto.image(self.path.removeprefix("/auto/image/"))
                    mime = "image/jpeg"
                else:
                    data = None
            if data is None:
                return self.send_error(404)
            return self.reply(data, mime)

    def auto_post(self):
        if self.path.startswith("/auto/"):
            term = self.server.terminal
            try:
                with term.lock:
                    data = self.server.auto.request(
                        self.path.removeprefix("/auto/"), self.headers.get("X-Session"),
                        int(self.headers.get("X-Revision", "-1")), term.child is not None,
                    )
                return self.reply(data)
            except (ValueError, OSError) as exc:
                return self.reply({"error": str(exc)}, status=409)


class Viewer(AutoRoutes, live.Viewer):
    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/":
            return self.reply(self.server.page, "text/html")
        if self.path == "/auto" or self.path.startswith("/auto/"):
            return self.auto_get()
        return super().do_GET()

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Bridge") != self.server.key:
            return self.send_error(403)
        if self.path.startswith("/auto/"):
            return self.auto_post()
        self.send_error(404)

    def log_message(self, *args):
        pass


def make_auto_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Viewer)
    server.logs = live.LOGS
    server.key = secrets.token_hex(24)
    server.terminal = SimpleNamespace(lock=threading.RLock(), child=None)
    server.auto = AutoControl(LAB, True)
    server.auto_page = (HERE / "auto.html").read_text().replace("__KEY__", server.key).replace(
        "返回实机采集", "返回数字孪生"
    ).encode()
    page = live.PAGE.read_text(encoding="utf-8").replace("<html ", "<html data-live ", 1)
    server.page = link_panel(page).encode()
    return server


if __name__ == "__main__":
    with make_auto_server() as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.auto.shutdown()
