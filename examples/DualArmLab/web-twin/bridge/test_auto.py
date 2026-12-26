"""No devices or desktop launch. Use temporary session files and mock the child process."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import auto_control as control
from auto_worker import Panel, compare


class PanelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        config = self.root / "auto.json"
        control.write(config, {})
        override = patch.object(control, "CONFIG", config)
        override.start()
        self.addCleanup(override.stop)
        process = patch.object(control.subprocess, "Popen")
        self.spawn = process.start()
        self.addCleanup(process.stop)
        self.child = self.spawn.return_value
        self.child.poll.return_value = None
        self.manager = control.AutoControl(self.root, True, self.root / "logs")

    def send(self, action, busy=False):
        obj = self.manager
        return obj.request(action, obj.session, obj.revision, busy)

    def ready(self):
        self.send("open")
        self.addCleanup(self.manager.runtime.cleanup)
        obj = self.manager
        self.panel = Panel(obj.folder)
        for key in control.IMAGES:
            control.write(obj.folder / (key + ".jpg"), b"test")
        self.panel.notify("ready", "ok", modes=["hover", "place"])
        return obj.status()

    def test_initial_read_never_opens_devices(self):
        self.assertEqual(self.manager.status()["can"], ["open"])
        for request in ("place", "hover", "scan", "confirm", "RELEASE", "turn5", "../"):
            with self.assertRaises(ValueError):
                self.send(request)
        with self.assertRaises(ValueError):
            self.send("open", busy=True)
        self.spawn.assert_not_called()

    def test_one_terminal_reused_across_failed_scans(self):
        ready = self.ready()
        self.send("scan")
        with self.assertRaises(ValueError):
            self.send("place")
        self.assertEqual(self.panel.command(), "scan")
        self.panel.notify("error", "未确认占用")
        self.assertEqual(self.manager.status()["can"], ["scan", "close"])
        self.send("scan")
        self.assertEqual(self.panel.command(), "scan")
        self.panel.notify("ready", "ok", modes=["hover"])
        with self.assertRaises(ValueError):
            self.manager.request("hover", ready["session"], ready["revision"], False)
        with self.assertRaises(ValueError):
            self.send("place")
        self.send("hover")
        self.assertEqual(self.panel.command(), "hover")
        self.spawn.assert_called_once()
        self.assertNotIn("--execute", self.spawn.call_args.args[0])

    def test_stop_during_inflight_and_hold(self):
        start = self.ready()
        self.send("place")
        self.manager.request("stop", start["session"], start["revision"], False)
        with self.assertRaisesRegex(ValueError, "停止"):
            self.panel.check()
        self.panel.notify("holding", "等待现场确认", "RELEASE")
        self.assertEqual(self.manager.status()["state"], "holding")
        self.assertFalse(self.manager.status()["can"])
        self.child.terminate.assert_not_called()
        self.child.kill.assert_not_called()

    def test_stale_and_cross_session(self):
        self.ready()
        with self.assertRaises(ValueError):
            self.manager.request("stop", "old", 0, False)
        old = time.time() - 20
        os.utime(self.panel.root / "heartbeat", (old, old))
        with self.assertRaisesRegex(ValueError, "失联"):
            self.panel.check()
        os.utime(self.panel.root / "top.jpg", (old, old))
        self.assertIsNone(self.manager.image("top"))
        self.assertIsNone(self.manager.image("../auto.json"))
        self.assertNotIn("place", self.manager.status()["can"])

    def test_changed_plan_rejected(self):
        ref = dict(camera="a", start=[0]*6, target_mm=[0, 0, 20], release_xy_mm=[0, 0],
                   options={"until": "place"})
        compare(ref, ref)
        for changes in (dict(camera="b"), dict(start=[3]*6), dict(target_mm=[0, 4, 20]),
                        dict(release_xy_mm=[0, 4])):
            with self.assertRaises(ValueError):
                compare(ref, ref | changes)

    def test_missing_heartbeat_stops_command_wait(self):
        self.ready()
        (self.panel.root / "heartbeat").unlink()
        with self.assertRaisesRegex(ValueError, "失联"):
            self.panel.command()

    def test_missing_release_never_implies_success(self):
        self.ready()
        self.child.poll.return_value = 1
        status = self.manager.status()
        self.assertIn("核对设备状态", status["detail"])
        self.assertNotIn("place", status["can"])

    def test_idle_and_busy_reject_remote_actions(self):
        from types import SimpleNamespace

        from auto_server import AutoRoutes

        route = AutoRoutes()
        route.server = SimpleNamespace(server_port=8888)
        route.command = "POST"
        route.headers = {"Host": "127.0.0.1:8888"}
        self.assertFalse(route.allowed())
        route.headers["Origin"] = "http://127.0.0.1:8888"
        self.assertTrue(route.allowed())
        route.headers["Sec-Fetch-Site"] = "cross-site"
        self.assertFalse(route.allowed())
        route.headers["Host"] = "other.example"
        self.assertFalse(route.allowed())
