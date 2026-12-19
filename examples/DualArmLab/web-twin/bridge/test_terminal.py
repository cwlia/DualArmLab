"""Exercise loss of the bridge with an inert process in a separate session."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from terminal import Terminal

HERE = Path(__file__).resolve().parent
WORKER = """
import os, sys, time
from pathlib import Path

root = Path(sys.argv[1])
assert sys.stdin.isatty()
try:
    (root / 'armed').write_text(str(os.getpid()))
    while True:
        time.sleep(0.01)
except KeyboardInterrupt:
    print('stopping', flush=True)
finally:
    (root / 'cleanup').touch()
"""
HOST = """
import sys, time
from pathlib import Path
from terminal import Terminal

term = Terminal([sys.executable, '-c', sys.argv[1], sys.argv[2]], Path.cwd())
term.start()
while True:
    time.sleep(0.02)
"""


def wait_for(path: Path, seconds: float = 3.0) -> bool:
    """Bound waits even if the bridge fails to start or fails to stop."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if path.exists() and (path.name != "armed" or path.read_text()):
            return True
        time.sleep(0.02)
    return False


class TerminalTests(unittest.TestCase):
    def test_parent_death(self):
        """Even an uncatchable bridge exit must interrupt the synthetic command."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with subprocess.Popen([sys.executable, "-c", HOST, WORKER, tmp], cwd=HERE) as host:
                    try:
                        self.assertTrue(wait_for(root / "armed"))
                        host.send_signal(sig)
                        host.wait(timeout=3)
                        self.assertTrue(wait_for(root / "cleanup"))
                    finally:
                        host.kill()
                        if (root / "armed").exists() and not (root / "cleanup").exists():
                            os.kill(int((root / "armed").read_text()), signal.SIGINT)

    def test_shutdown(self):
        """Graceful shutdown waits for cleanup, blocks restarts and rejects stale requests."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            term = Terminal([sys.executable, "-c", WORKER, tmp], HERE)
            term.start()
            try:
                self.assertTrue(wait_for(root / "armed"))
                term.heartbeat()
            finally:
                term.shutdown()
            self.assertFalse(term.state()["active"])
            self.assertTrue((root / "cleanup").is_file())
            self.assertIn("stopping", term.state()["output"])
            with self.assertRaises(ValueError):
                term.start()

    def test_loss_of_heartbeat(self):
        """A live bridge with no more page updates must stop its capture too."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            term = Terminal([sys.executable, "-c", WORKER, tmp], HERE)
            term.start()
            try:
                self.assertTrue(wait_for(root / "armed"))
                self.assertTrue(wait_for(root / "cleanup", 7))
                self.assertTrue(term.finished.wait(2))
                self.assertEqual(term.state()["code"], 124)
            finally:
                if term.state()["active"]:
                    term.send("stop", term.run_id)
