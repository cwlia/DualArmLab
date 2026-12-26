"""Review original camera files. Only completed, identified sessions can be moved."""

import os
import re
import stat
import struct
import subprocess
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import BinaryIO

STAMP = r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9]{6}"
CAMERAS = ("wrist", "top")


class Recordings:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.bin = self.root / ".discarded"

    def folder(self, name: str, discarded: bool = False) -> Path:
        if not re.fullmatch(STAMP, name):
            raise ValueError("录像编号无效。")
        base = self.bin if discarded else self.root
        path = base / name
        if base.is_symlink() or self.root.is_symlink() or path.is_symlink():
            raise ValueError("不能打开链接目录。")
        return path

    def current(self, output: str) -> str:
        match = re.search(
            r"(?m)^本次双摄目录\s+" + re.escape(str(self.root)) + "/(" + STAMP + r")\s*$", output
        )
        return match[1] if match else ""

    def cameras(self, name: str, discarded: bool = False) -> list[str]:
        path = self.folder(name, discarded)
        return [
            cam
            for cam in CAMERAS
            if (f := path / f"{cam}.mp4").is_file() and not f.is_symlink() and f.stat().st_size > 0
        ]

    def inventory(self) -> list[dict]:
        result = []
        for discarded, base in [(False, self.root), (True, self.bin)]:
            if base.is_symlink() or not base.is_dir():
                continue
            for path in sorted(base.iterdir(), reverse=True):
                if not re.fullmatch(STAMP, path.name) or path.is_symlink() or not path.is_dir():
                    continue
                cams = self.cameras(path.name, discarded)
                if cams:
                    result.append({"name": path.name, "cameras": cams, "discarded": discarded})
        return result

    def move(self, name: str, restore: bool = False) -> None:
        src = self.folder(name, restore)
        dst = self.folder(name, not restore)
        if not self.cameras(name, restore) or dst.exists():
            raise ValueError("本轮录像不存在或目标重名，未移动。")
        files = list(src.iterdir())
        if any(
            f.name not in {"wrist.mp4", "top.mp4", "时间戳.csv"} or f.is_symlink() or not f.is_file()
            for f in files
        ):
            raise ValueError("目录含有其他文件，未移动。")
        # Avoid moving an externally recorded session that is still being written.
        check = subprocess.run(["/usr/bin/fuser", "-s", *files], capture_output=True, timeout=2)
        if check.returncode != 1 or check.stderr:
            raise ValueError("文件仍被占用，请稍后再试。")
        dst.parent.mkdir(mode=0o700, exist_ok=True)
        src.rename(dst)

    def open_video(self, name: str, camera: str) -> BinaryIO:
        if camera not in CAMERAS:
            raise ValueError("未知机位。")
        path = self.folder(name) / f"{camera}.mp4"
        file = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            file.close()
            raise ValueError("无效的录像文件。")
        return file


def latest_fragment(file: BinaryIO, size: int) -> bytes | None:
    """Locate the latest complete GOP in a growing fragmented MP4 without reading mdat payloads."""
    offset = init = start = end = 0
    pending = None
    while offset + 8 <= size:
        file.seek(offset)
        length, kind = struct.unpack(">I4s", file.read(8))
        if length == 1 and offset + 16 <= size:
            (length,) = struct.unpack(">Q", file.read(8))
        if length < 8 or offset + length > size:
            break
        if kind == b"moov":
            init = offset + length
        elif kind == b"moof":
            pending = offset
        elif kind == b"mdat" and pending is not None:
            start, end = pending, offset + length
            pending = None
        offset += length
    if not init or not end or init + end - start > 16 * 1024 * 1024:
        return None
    file.seek(0)
    header = file.read(init)
    file.seek(start)
    return header + file.read(end - start)


def send_video(handler: BaseHTTPRequestHandler, file: BinaryIO, preview: bool) -> None:
    size = os.fstat(file.fileno()).st_size
    if preview:
        fragment = latest_fragment(file, size)
        if not fragment:
            handler.send_response(204)
            handler.end_headers()
            return
        handler.send_response(200)
        handler.send_header("X-Video-Size", str(size))
        length = len(fragment)
    else:
        request = handler.headers.get("Range")
        first, last = 0, size - 1
        if request:
            match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", request)
            if not match or not any(match.groups()):
                first = size
            elif not match[1]:
                first = max(0, size - int(match[2]))
            else:
                first = int(match[1])
                if match[2]:
                    last = min(int(match[2]), last)
        if first > last:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.end_headers()
            return
        handler.send_response(206 if request else 200)
        handler.send_header("Accept-Ranges", "bytes")
        if request:
            handler.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        file.seek(first)
        length = last - first + 1
    handler.send_header("Content-Type", "video/mp4")
    handler.send_header("Content-Length", str(length))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
    handler.end_headers()
    if preview:
        handler.wfile.write(fragment)
    else:
        while length:
            chunk = file.read(min(length, 128 * 1024))
            if not chunk:
                break
            handler.wfile.write(chunk)
            length -= len(chunk)
