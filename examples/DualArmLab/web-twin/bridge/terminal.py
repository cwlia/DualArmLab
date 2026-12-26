"""Forward a single configured interactive command. No shell, device or dataset access."""

import codecs
import errno
import os
import pty
import re
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# Page polls every 350 ms. Missing all authenticated polls (or a stalled
# bridge) must also fail closed when the parent still owns its pipe.
HEARTBEAT_TIMEOUT = 5.0
TURN_PROMPT = "。30 秒内输入 TURN5 确认，其他输入取消 >"
_J5 = r" J5 实测 -?\d+，单圈试算 \d+"
_TURN_LINE = re.compile(rf"仅清以下圈数。(主臂{_J5}(?:、从臂{_J5})?|从臂{_J5}){re.escape(TURN_PROMPT)}")


def _supervise(argv: list[str]) -> int:
    """Own the PTY until cleanup finishes, even after the bridge is killed.

    The bridge is the sole writer of stdin. EOF is both an explicit stop and
    parent-death notification. The worker never inherits the control pipe.
    """
    # A launcher started in the background may have inherited ignored SIGINT.
    # The Python worker must see Ctrl+C even in that case.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    master, slave = pty.openpty()
    try:
        with subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave) as worker:
            os.close(slave)
            slave = -1
            try:
                return _relay(master, worker)
            finally:
                if worker.poll() is None:
                    worker.send_signal(signal.SIGINT)
                    worker.wait()
    finally:
        os.close(master)
        if slave >= 0:
            os.close(slave)


def _relay(master: int, worker: subprocess.Popen) -> int:
    """Forward output without letting a blocked or dead reader delay SIGINT."""
    control, output = sys.stdin.fileno(), sys.stdout.fileno()
    os.set_blocking(output, False)
    poller = select.poll()
    poller.register(master, select.POLLIN)
    poller.register(control, select.POLLIN)
    deadline = time.monotonic() + HEARTBEAT_TIMEOUT
    stopping = False
    lost = False
    connected = True
    while True:
        timeout = 0.2 if stopping else max(0, min(0.2, deadline - time.monotonic()))
        ready = dict(poller.poll(timeout * 1000))
        if not stopping:
            now = time.monotonic()
            # POLLHUP wins even when an earlier confirmation is still buffered.
            closed = ready.get(control, 0) & (select.POLLHUP | select.POLLERR)
            if not connected or closed or now >= deadline:
                lost = not connected or now >= deadline
                poller.unregister(control)
                worker.send_signal(signal.SIGINT)
                stopping = True
            elif control in ready:
                message = os.read(control, 4096)
                if message:
                    deadline = now + HEARTBEAT_TIMEOUT
                    if b"5" in message and b"y" not in message:
                        os.write(master, b"TURN5\n")
                    elif b"y" in message:
                        os.write(master, b"y\n")
        if master in ready:
            try:
                block = os.read(master, 4096)
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise
                block = b""
            if not block:
                # PTY EOF alone is not proof of process exit.
                if worker.poll() is None and not stopping:
                    worker.send_signal(signal.SIGINT)
                break
            if connected:
                try:
                    connected = os.write(output, block) == len(block)
                except (BrokenPipeError, BlockingIOError):
                    connected = False
        elif worker.poll() is not None:
            break
    code = worker.wait()
    # Preserve worker failures and distinguish a watchdog stop from normal completion.
    return code if code or not lost else 124


class Terminal:
    def __init__(self, argv: list[str], cwd: Path, prompt: str | None = None) -> None:
        self.argv = argv
        self.cwd = cwd
        self.prompt = prompt
        self.lock = threading.RLock()
        self.child = None
        self.output = ""
        self.code = None
        self.stopping = self.confirmed = self.turn_confirmed = False
        self.run_id = 0
        self.prefix = ""
        self.start_token: str | None = None
        self.closed = False
        self.finished = threading.Event()
        self.finished.set()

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
            turn = None
            if running and self.confirmed and not self.stopping and not self.turn_confirmed:
                turn = _TURN_LINE.fullmatch(self.output.rstrip().rsplit("\n", 1)[-1])
            return {
                "active": running,
                "run": self.run_id,
                "waiting": bool(waiting),
                "turn_waiting": bool(turn),
                "turn_detail": turn[1] if turn else "",
                "stopping": self.stopping,
                "output": self.output,
                "code": self.code,
                "confirmed": self.confirmed,
            }

    def start(self, token: str | None = None) -> None:
        with self.lock:
            if self.child is not None:
                raise ValueError("本轮命令还在执行，请勿重复启动。")
            if self.closed:
                raise ValueError("桥接服务正在退出。")
            self.child = subprocess.Popen(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), *self.argv],
                cwd=self.cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                bufsize=0,
            )
            self.start_token = token
            self.finished.clear()
            self.run_id += 1
            self.output = self.prefix = ""
            self.code = None
            self.confirmed = self.stopping = self.turn_confirmed = False
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                block = self.child.stdout.read(8192)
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
                self.child.stdout.close()
                self.child.stdin.close()
                self.child = None
                self.stopping = False
                self.code = code
                if code == 124:
                    self.output += "\n采集控制连接中断，已请求停止。请核对卸力与保存结果。"
                self.finished.set()

    def send(self, action: str, run_id: int) -> None:
        with self.lock:
            if self.child is None or self.run_id != run_id:
                raise ValueError("命令已结束或已切换到新一轮。")
            if action == "stop":
                if not self.stopping:
                    self.child.stdin.close()
                    self.stopping = True
            elif action == "confirm" and self.state()["waiting"]:
                self.child.stdin.write(b"y")
                self.confirmed = True
            elif action == "turn5" and self.state()["turn_waiting"]:
                self.child.stdin.write(b"5")
                self.turn_confirmed = True
            else:
                raise ValueError("当前终端没有等待此操作。")

    def cancel_start(self, run_id: int, token: str) -> None:
        """Stop only the matching in-flight start, regardless of HTTP arrival order."""
        with self.lock:
            if run_id == self.run_id and self.child is None:
                # Invalidate the pending start before it can launch a process.
                self.run_id += 1
                self.start_token = None
            elif run_id + 1 == self.run_id and token == self.start_token:
                self.send("stop", self.run_id)
            else:
                raise ValueError("启动请求已失效。")

    def heartbeat(self) -> None:
        """Renew the lease only on an authenticated poll."""
        with self.lock:
            if self.child is not None and not self.stopping:
                try:
                    self.child.stdin.write(b".")
                except BrokenPipeError:
                    self.stopping = True

    def shutdown(self) -> None:
        """Prevent new starts and await the current command's normal teardown."""
        with self.lock:
            self.closed = True
            if self.child is not None:
                self.send("stop", self.run_id)
        if not self.finished.wait(timeout=15):
            print("采集进程仍未退出，无法确认卸力。", file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(_supervise(sys.argv[1:]))
