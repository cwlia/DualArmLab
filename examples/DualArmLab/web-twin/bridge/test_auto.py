"""No devices or desktop launch. Use temporary session files and mock the child process."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import auto_control as control
from auto_worker import Panel, compare, lock_preview, result_detail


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
        self.assertEqual(self.manager.status()["can"], ["open", "open_slots"])
        for request in ("place", "hover", "scan", "scan_slots_4", "place_slots_4",
                        "confirm", "RELEASE", "turn5", "../"):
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
        self.assertEqual(self.manager.status()["can"], ["scan", "close", *control.SLOT_SCANS])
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

    def test_slot_open_requires_explicit_scan_and_exclusive_count(self):
        with self.assertRaises(ValueError):
            self.send("open_slots", busy=True)
        self.send("open_slots")
        self.addCleanup(self.manager.runtime.cleanup)
        panel = Panel(self.manager.folder)
        self.assertTrue((panel.root / "manual_scan").is_file())
        panel.notify("preview", "ok")
        for key in control.IMAGES:
            control.write(panel.root / (key + ".jpg"), b"test")
        for bad in ("scan_slots_0", "scan_slots_5", "scan_slots_04", "place_slots_4", "place", "hover"):
            with self.assertRaises(ValueError):
                self.send(bad)
        self.send("scan_slots_4")
        self.assertEqual(panel.command(), "scan_slots_4")
        panel.notify("ready", "ok", modes=["place_slots_4"])
        with self.assertRaises(ValueError):
            self.send("place_slots_3")
        for bad in ("place", "hover", "place_slots_0", "place_slots_5"):
            with self.assertRaises(ValueError):
                self.send(bad)
        ready = self.manager.status()
        self.assertIn("place_slots_4", ready["can"])
        self.send("scan_slots_1")
        self.assertEqual(panel.command(), "scan_slots_1")
        panel.notify("ready", "ok", modes=["place_slots_1"])
        with self.assertRaises(ValueError):
            self.manager.request("place_slots_4", ready["session"], ready["revision"], False)
        with self.assertRaises(ValueError):
            self.send("place_slots_4")
        self.send("place_slots_1")
        self.assertEqual(panel.command(), "place_slots_1")
        with self.assertRaises(ValueError):
            self.send("place_slots_1")

    def test_single_preview_cannot_start_slots_or_use_ambiguous_modes(self):
        self.ready()
        for modes in (["hover", "place"], ["hover", "place_slots_2"], ["place_slots_2", "place_slots_3"]):
            self.panel.notify("ready", "ok", modes=modes)
            with self.assertRaises(ValueError):
                self.send("place_slots_2")

    def test_slot_preview_all_candidates_must_still_match(self):
        cubes = [{"cube_mm": [210, 0, 20]}, {"cube_mm": [270, 0, 20]}]
        options = dict(until="place", blocks=2, act_slots=True)
        ref = dict(camera="a", start=[0]*6, target_mm=[210, 0, 20], release_xy_mm=[240, -120],
                   candidates=cubes, options=options, target_yaw_deg=44.0)
        compare(ref, ref | {"candidates": cubes[::-1], "target_yaw_deg": -44.0})
        for bad in (None, float("nan"), 36.0):
            with self.assertRaises(ValueError):
                compare(ref, ref | {"target_yaw_deg": bad})
        for changes in (
            dict(options=options | {"blocks": 1}), dict(options=options | {"act_slots": False}),
            dict(candidates=cubes[:1]), dict(candidates=[cubes[0], {"cube_mm": [267, 0, 20]}]),
            dict(release_xy_mm=[240, -117]), dict(target_mm=[270, 0, 20]),
        ):
            with self.assertRaises(ValueError):
                compare(ref, ref | changes)

    def test_slot_result_counts_and_release(self):
        result = dict(session_completed=True, stop={"torque_release_verified": True},
                      config={"blocks": 4, "act_slots": True}, counts={"placed": 4},
                      unverified=0, reviewed_releases=4)
        self.assertIn("全部 4 块", result_detail(result, "place_slots_4"))
        unknown = result | dict(counts={"placed": 3}, unverified=1)
        detail = result_detail(unknown, "place_slots_4")
        self.assertNotIn("全部", detail)
        self.assertIn("待核对 1 块", detail)
        for changes in (dict(stop={}), dict(session_completed=False), dict(task_error="中断"),
                        dict(counts={"placed": 3}), dict(unverified=1), dict(config={"blocks": 4})):
            with self.assertRaises(RuntimeError):
                result_detail(result | changes, "place_slots_4")
        self.ready()
        self.panel.slots = 4
        self.panel.notify("running", "已验收", "placed")
        self.panel.notify("running", "待复核", "placement_unverified")
        self.assertIn("已确认 1 · 待核对 1", self.manager.status()["detail"])

    def test_slot_lock_checks_new_occupancy_and_never_retargets(self):
        import numpy as np

        from scripts.DualArmLab.pick.free_area import FreeArea
        from scripts.DualArmLab.pick.scene import Rim
        from scripts.DualArmLab.pick.validation import SlotScene

        corners = np.array([[0, 0], [104, 0], [104, 82], [0, 82]], dtype=float)
        rim = Rim(corners.copy(), corners, 42, blue=True)
        distance = np.full((83, 105), 22.0)
        area = FreeArea(np.zeros(2), distance, distance.copy())
        fresh = SlotScene((), (), rim, areas=(area,))
        old = dict(act_slots=True, options={"blocks": 4}, release_xy_mm=[52, 40],
                   rim_colour="blue", rim_mm=corners.tolist())
        locked = lock_preview(fresh, old, 4)
        np.testing.assert_array_equal(locked.slots(), [[52, 40]])
        self.assertIsNone(fresh.preferred_slot)
        for changes in (dict(rim_colour="white"), dict(rim_mm=(corners + [0, 6]).tolist()),
                        dict(release_xy_mm=[1, 1]), dict(release_xy_mm=None), dict(options={"blocks": 1})):
            with self.assertRaises(ValueError):
                lock_preview(fresh, old | changes, 4)
        distance[40, 52] = 0
        self.assertTrue(fresh.safe_slot(np.array([30, 40])))
        with self.assertRaisesRegex(ValueError, "净空"):
            lock_preview(fresh, old, 4)
        with self.assertRaisesRegex(ValueError, "净空"):
            locked.slots()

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
