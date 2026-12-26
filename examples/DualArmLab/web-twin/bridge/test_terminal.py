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


class TurnPromptTests(unittest.TestCase):
    def test_turn_prompt_requires_exact_roles_and_readings(self):
        from terminal import TURN_PROMPT

        term = Terminal([], HERE, "start >")
        term.child = object()
        term.confirmed = True
        for role in ("主臂", "从臂", "双臂", "未知"):
            detail = f"{role} J5 实测 -3011，单圈试算 1085"
            term.output = "仅清以下圈数。" + detail + TURN_PROMPT
            self.assertEqual(term.state()["turn_waiting"], role in ("主臂", "从臂"))
        term.output = TURN_PROMPT
        self.assertFalse(term.state()["turn_waiting"])

    def test_turn_needs_a_separate_confirmation_for_the_active_run(self):
        from terminal import TURN_PROMPT

        detail = "主臂 J5 实测 5071，单圈试算 975、从臂 J5 实测 5181，单圈试算 1085"
        prompt = "仅清以下圈数。" + detail + TURN_PROMPT

        program = (
            "import time\n"
            "assert input('start > ') == 'y'\n"
            f"assert input({prompt!r}) == 'TURN5'\n"
            "print('ok', flush=True)\n"
        )
        term = Terminal([sys.executable, "-c", program], HERE, "start >")
        term.start()
        try:
            def wait_for_state(field):
                for _ in range(100):
                    if term.state()[field]:
                        return
                    time.sleep(0.02)
                self.fail(term.state()["output"])

            wait_for_state("waiting")
            run = term.run_id
            with self.assertRaises(ValueError):
                term.send("turn5", run)
            term.send("confirm", run)
            wait_for_state("turn_waiting")
            self.assertEqual(term.state()["turn_detail"], detail)
            with self.assertRaises(ValueError):
                term.send("confirm", run)
            with self.assertRaises(ValueError):
                term.send("turn5", run - 1)
            term.send("turn5", run)
            with self.assertRaises(ValueError):
                term.send("turn5", run)
            self.assertTrue(term.finished.wait(2))
            self.assertEqual(term.state()["code"], 0)
            self.assertIn("ok", term.state()["output"])
        finally:
            term.shutdown()
