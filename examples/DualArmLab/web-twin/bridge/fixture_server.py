"""Use the original encoder and confirmation with an inert callback and synthetic frames."""

import sys
import tempfile
import time
from pathlib import Path

from bridge import LAB, PROMPT, PYTHON, Terminal, make_server


def simulated() -> None:
    """Wait for the interrupt that normally stops teleoperation."""
    print("测试回调，开始跟随。")
    try:
        time.sleep(90)
    except KeyboardInterrupt:
        print("测试回调收到 SIGINT。")


def fixture(root: Path) -> None:
    """Record synthetic frames and request confirmation in the test terminal."""
    import numpy as np

    sys.path.insert(0, str(LAB / "scripts/DualArmLab"))
    from record_video import confirm_teleop, video_writer

    assert sys.stdin.isatty() and sys.stdout.isatty()
    folder = root / "2026-12-15_21-30-00_000123"
    folder.mkdir(exist_ok=True)
    print(f"本次双摄目录  {folder}")
    (folder / "时间戳.csv").write_text("test")
    for key in ["wrist", "top"]:
        with video_writer(folder / (key + ".mp4"), 640, 480, 30) as write:
            frame = np.full(
                (480, 640, 3), [36, 88, 140] if key == "wrist" else [32, 133, 105], dtype=np.uint8
            )
            for i in range(128):
                image = frame.copy()
                image[128:320, 4 * i : 4 * i + 80] = 240
                write(image, i * 3000)
    print("双摄已就绪，模拟测试")
    confirm_teleop(lambda: True, simulated)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    assert root.parent == Path(tempfile.gettempdir()).resolve() and root.name.startswith("bridge-test-")
    if sys.argv[2:] == ["--fixture"]:
        fixture(root)
    else:
        terminal = Terminal(
            [str(PYTHON), "-B", str(Path(__file__).resolve()), str(root), "--fixture"], LAB, PROMPT
        )
        with make_server(0, terminal, root) as server:
            server.logs = root / "logs"
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
