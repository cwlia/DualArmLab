"""Offline checks for SO-101 calibration loading, with no motor or user files."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import live


class CalibrationTest(unittest.TestCase):
    """Load synthetic dual-arm calibration with the same paths as the local viewer."""

    def setUp(self) -> None:
        """Create a valid pair in an isolated calibration root."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        env = patch.dict(os.environ, HF_LEROBOT_CALIBRATION=str(root))
        env.start()
        self.addCleanup(env.stop)
        self.config = root / "config.yaml"
        config = {}
        for key, role, subdir in (
            ("teleop", "leader", "teleoperators"),
            ("robot", "follower", "robots"),
        ):
            config[key] = {"id": role, "type": "so101_" + role, "use_degrees": True}
            self.path = root / subdir / ("so_" + role) / (role + ".json")
            self.path.parent.mkdir(parents=True)
            self.data = {
                name: {"id": i, "drive_mode": 0, "range_min": 400, "range_max": 2400 + i}
                for i, name in enumerate(live.JOINTS, 1)
            }
            self.path.write_text(json.dumps(self.data))
        self.config.write_text(json.dumps(config))

    def test_spans(self) -> None:
        """Read in joint order, and use the follower's own travel."""
        self.data["wrist_flex"]["range_min"] = 200
        self.path.write_text(json.dumps(self.data))
        self.assertEqual(
            live.calibration_spans(self.config),
            [2001, 2002, 2003, 2004, 2005, 2006, 2001, 2002, 2003, 2204, 2005, 2006],
        )

    def test_invalid_pair(self) -> None:
        """Reject incomplete or incompatible data instead of mixing model and local arms."""
        for key, value in (
            ("id", 2),
            ("range_min", -1),
            ("range_max", 4096),
            ("range_max", 400),
            ("range_min", False),
            ("drive_mode", 1),
        ):
            with self.subTest(key=key, value=value):
                joint = {**self.data["wrist_flex"], key: value}
                self.path.write_text(json.dumps({**self.data, "wrist_flex": joint}))
                self.assertIsNone(live.calibration_spans(self.config))
        self.path.write_text("{")
        self.assertIsNone(live.calibration_spans(self.config))
        self.path.unlink()
        self.assertIsNone(live.calibration_spans(self.config))
