"""Inject interrupts in the JSONL producer without opening robot devices."""

import json
from pathlib import Path
from queue import Full

import pytest

from scripts.DualArmLab.motion_log import MotionLog

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("when", ["before_put", "after_put", "queue_full"])
@pytest.mark.parametrize("write_ok", [True, False])
def test_interrupted_frame_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str, write_ok: bool
) -> None:
    log = MotionLog(directory=tmp_path)
    enqueue = log._queue.put
    interrupted = False

    def inject(row, **kwargs):
        nonlocal interrupted
        if not interrupted and row is not None and row.get("seq") == 2:
            interrupted = True
            if when == "after_put":
                enqueue(row, **kwargs)
            elif when == "queue_full":
                raise Full
            raise KeyboardInterrupt
        enqueue(row, **kwargs)

    monkeypatch.setattr(log._queue, "put", inject)
    tail: dict[str, object] = {"write_ok": write_ok, "t_obs_ns": 1234}
    if write_ok:
        tail.update(t_write_ns=1235, action_sent=[1.0] * 6)
    with pytest.raises(KeyboardInterrupt), log.session():
        log.frame(1.0, {"write_ok": True, "t_obs_ns": 1230})
        log.frame(1.02, tail)
        assert when == "queue_full"
        raise KeyboardInterrupt

    (path,) = tmp_path.glob("*.jsonl")
    rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    stop = rows[-1]
    assert stop["event"] == "stop" and stop["reason"] == "KeyboardInterrupt"
    assert stop["frames"] == 2 and stop["torque_release_verified"] is None
    frames = [row for row in rows if row["event"] == "frame"]
    if when == "queue_full":
        assert len(frames) == 1 and stop["dropped"] == 1
        return
    assert stop["dropped"] == 0
    assert [row["seq"] for row in frames] == [1, 2]
    assert frames[-1]["dt_ms"] == 20.0
    assert tail.items() <= frames[-1].items()
    assert ("action_sent" in frames[-1]) is write_ok
