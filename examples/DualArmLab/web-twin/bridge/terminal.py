"""Forward a single configured interactive command. No shell, device or dataset access."""

import codecs
import errno
import os
import pty
import signal
import subprocess
import threading
from pathlib import Path


class Terminal:
    def __init__(self, argv: list[str], cwd: Path, prompt: str | None = None) -> None:
        self.argv = argv
        self.cwd = cwd
        self.prompt = prompt
        self.lock = threading.RLock()
        self.child = None
        self.output = ""
        self.code = None
        self.stopping = self.confirmed = False
        self.run_id = 0
        self.prefix = ""

    def state(self) -> dict:
        with self.lock:
            running = self.child is not None
            waiting = (
                running
                and self.prompt
                and self.output.rstrip().endswith(self.prompt)
                and not self.stopping
                and not self.confirmed
            )
            return {
                "active": running,
                "run": self.run_id,
                "waiting": bool(waiting),
                "stopping": self.stopping,
                "output": self.output,
                "code": self.code,
                "confirmed": self.confirmed,
            }

    def start(self) -> None:
        with self.lock:
            if self.child is not None:
                raise ValueError("本轮命令还在执行，请勿重复启动。")
            master, slave = pty.openpty()
            try:
                self.child = subprocess.Popen(
                    self.argv, cwd=self.cwd, stdin=slave, stdout=slave, stderr=slave, start_new_session=True
                )
            except Exception:
                os.close(master)
                raise
            finally:
                os.close(slave)
            self.run_id += 1
            self.output = self.prefix = ""
            self.code = None
            self.confirmed = self.stopping = False
            self.master = master
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                block = os.read(self.master, 8192)
                if not block:
                    break
                with self.lock:
                    text = decoder.decode(block)
                    self.prefix = (self.prefix + text)[:4096]
                    self.output = (self.output + text)[-16000:]
        except OSError as exc:
            if exc.errno != errno.EIO:
                with self.lock:
                    self.output += f"\n读取终端失败 {exc}"
        finally:
            code = self.child.wait()
            with self.lock:
                os.close(self.master)
                self.child = None
                self.stopping = False
                self.code = code

    def send(self, action: str, run_id: int) -> None:
        with self.lock:
            if self.child is None or self.run_id != run_id:
                raise ValueError("命令已结束或已切换到新一轮。")
            if action == "stop":
                if not self.stopping:
                    self.child.send_signal(signal.SIGINT)
                    self.stopping = True
            elif action == "confirm" and self.state()["waiting"]:
                os.write(self.master, b"y\n")
                self.confirmed = True
            else:
                raise ValueError("当前终端没有等待此操作。")
