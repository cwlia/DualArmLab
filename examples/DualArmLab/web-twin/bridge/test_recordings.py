import struct
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from recordings import Recordings, latest_fragment


class TestClips(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.service = Recordings(self.root)
        self.name = "2026-12-15_22-00-00_012345"
        self.directory = self.root / self.name
        self.directory.mkdir()
        (self.directory / "top.mp4").write_bytes(b"original")

    def test_only_closed_video_folder(self) -> None:
        self.assertEqual(self.service.inventory()[0]["cameras"], ["top"])
        with (self.directory / "top.mp4").open("rb"), self.assertRaises(ValueError):
            self.service.move(self.name)
        (self.directory / "additional.txt").write_text("unrelated")
        with self.assertRaises(ValueError):
            self.service.move(self.name)
        self.assertTrue(self.directory.exists())

    def test_invalid_paths(self) -> None:
        with self.assertRaises(ValueError):
            self.service.open_video("../" + self.name, "wrist")
        with self.assertRaises(ValueError):
            self.service.open_video(self.name, "../other")
        (self.directory / "wrist.mp4").symlink_to(self.directory / "top.mp4")
        with self.assertRaises(OSError):
            self.service.open_video(self.name, "wrist")
        with self.assertRaises(ValueError):
            self.service.move(self.name)

    def test_partial_fragment(self) -> None:
        def atom(tag: bytes, payload: bytes = b"") -> bytes:
            return struct.pack(">I4s", 8 + len(payload), tag) + payload

        header = atom(b"ftyp") + atom(b"moov")
        data = header + atom(b"moof") + atom(b"mdat", b"old")
        latest = atom(b"moof") + atom(b"mdat", b"complete")
        incomplete = atom(b"moof") + atom(b"mdat", b"growing")[:-3]
        data += latest + incomplete
        self.assertEqual(latest_fragment(BytesIO(data), len(data)), header + latest)


if __name__ == "__main__":
    unittest.main()
