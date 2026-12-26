"""Offline checks for the twin's optional single-trial capture mode."""

import unittest

from bridge import ARGS, capture_args


class PickCaptureTests(unittest.TestCase):
    def test_regular_capture_is_unchanged(self):
        self.assertEqual(capture_args(None), ARGS)
        self.assertEqual(ARGS[-2:], ["video", "--teleop"])

    def test_each_pick_is_one_numbered_trial(self):
        command = capture_args("pilot,P1,B2,BPilot01,C01W1,C01")
        self.assertEqual(command[:4], [*ARGS[:2], "record", "collect"])
        self.assertEqual(
            dict(zip(command[4::2], command[5::2], strict=True)),
            {
                "--split": "pilot",
                "--cube": "P1",
                "--box": "B2",
                "--batch-id": "BPilot01",
                "--config-id": "C01W1",
                "--calibration-id": "C01",
            },
        )

    def test_untrusted_or_missing_fields(self):
        for value in ("", "pilot,P1,B2,../B,C01,C01", "train,P1,B1,--force,A,B", "val,P6,B1,A,A,B",
                      "train,P1,B1,A,A,B,--episodes,2", "control,P1,B1,A,A,B"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                capture_args(value)


class PreferencesTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from bridge import PickSettings

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = PickSettings(self.root)

    def test_reopen_and_change_box_preserves_batch(self):
        from bridge import PickSettings

        first = self.settings.prepare("pilot,P1,B1,auto,C01W1,C01")
        again = PickSettings(self.root)
        self.assertEqual(again.last.split(",")[:3], ["pilot", "P1", "B1"])
        second = again.prepare("pilot,P1,B2,auto,C01W1,C01")
        self.assertEqual(first[first.index("--batch-id") + 1], second[second.index("--batch-id") + 1])
        self.assertNotIn("--trial-id", second)
        self.assertEqual(again.prepare(None), ARGS)
        self.assertEqual(PickSettings(self.root).last.split(",")[2], "B2")

    def test_new_batch_for_split_station_calibration_and_explicit_request(self):
        batches = set()
        for trial in ("pilot,P1,B1,auto,C01,C01", "train,P1,B1,auto,C01,C01",
                      "train,P1,B1,auto,C02,C01", "train,P1,B1,auto,C02,C02",
                      "train,P1,B1,new,C02,C02"):
            command = self.settings.prepare(trial)
            batches.add(command[command.index("--batch-id") + 1])
        self.assertEqual(len(batches), 5)

    def test_invalid_input_does_not_replace_config_or_reuse_exported_batch(self):
        value = "pilot,P1,B1,auto,C01,C01"
        self.settings.prepare(value)
        previous = self.settings.last
        for bad in ("pilot,P1,B1,auto,../BAD,C01", "pilot,P1,B1,arbitrary,C01,C01"):
            with self.assertRaises(ValueError):
                self.settings.prepare(bad)
            self.assertEqual(self.settings.last, previous)
        (self.root / previous.split(",")[3] / "dataset_raw").mkdir(parents=True)
        self.settings.prepare(value)
        self.assertNotEqual(self.settings.last, previous)


class CaptureInterlockTests(unittest.TestCase):
    """Exercise both POST routes without opening sockets, terminals or cameras."""

    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import auto_control
        from bridge import Bridge, PickSettings, Terminal

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        config = root / "auto.json"
        config.write_text("{}")
        override = patch.object(auto_control, "CONFIG", config)
        override.start()
        self.addCleanup(override.stop)
        process = patch.object(auto_control.subprocess, "Popen")
        self.spawn = process.start()
        self.addCleanup(process.stop)
        self.term = Terminal(ARGS, root)
        self.auto = auto_control.AutoControl(root, True, root / "logs")
        self.request = Bridge.__new__(Bridge)
        self.request.server = SimpleNamespace(
            terminal=self.term, auto=self.auto, key="test", server_port=9000,
            pick_available=True, pick_settings=PickSettings(root),
        )
        self.request.command = "POST"
        self.request.headers = {
            "Host": "127.0.0.1:9000", "Origin": "http://127.0.0.1:9000", "X-Bridge": "test",
            "X-Run": "0", "X-Session": self.auto.session, "X-Revision": "0",
        }
        self.request.reply = Mock()

    def test_capture_blocks_opening_auto_preview(self):
        self.assertIn("open", self.auto.status()["can"])
        self.term.child = object()
        self.request.path = "/auto/open"
        self.request.do_POST()
        self.assertEqual(self.request.reply.call_args.kwargs["status"], 409)
        self.spawn.assert_not_called()

    def test_auto_preview_blocks_capture_before_batch_creation(self):
        from unittest.mock import Mock

        self.auto.child = Mock()
        self.auto.child.poll.return_value = None
        self.request.path = "/start"
        self.request.headers["X-Pick"] = "pilot,P1,B1,auto,C01,C01"
        self.request.do_POST()
        self.assertEqual(self.request.reply.call_args.kwargs["status"], 409)
        self.assertIsNone(self.request.server.pick_settings.last)
        self.spawn.assert_not_called()
