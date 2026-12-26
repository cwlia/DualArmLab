"""离线检查部分出画、保护回程和低位复核的准入边界。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip, manual_collect as m

pytestmark = pytest.mark.dataset


@pytest.fixture
def partial():
    pytest.importorskip("cv2")
    images = np.full((16, 240, 320, 3), 230, dtype=np.uint8)
    images[:3, 180:, 120:205] = 0
    images[6:, 65:175, 104:210] = 0
    rows = [SimpleNamespace(wrist_frame=i) for i in range(len(images))]
    ev = dict(S=0, G=4, last_close_frame=12, contact_frame=14)
    return images, rows, ev


def test_bottom_edge_needs_full_target_before_final_close(partial):
    images, rows, ev = partial
    with pytest.raises(ValueError):
        clip.black_cube(images[0])
    clip._check_start(SimpleNamespace(get=images.__getitem__), rows, ev)
    assert ev["partial_start"]["full_before_close"] == [6, 11]
    assert ev["S"] == 0 and ev["G"] == 4


@pytest.mark.parametrize("case", ["tiny", "side", "second", "moves", "repeat", "late", "absent"])
def test_edge_visibility_is_not_a_bypass(partial, case):
    images, rows, ev = partial
    if case == "tiny":
        images[0, :222] = 230
    elif case == "side":
        images[0, 180:, :120] = 0
    elif case == "second":
        images[0, 80:150, 100:190] = 0
    elif case == "moves":
        images[2] = np.roll(images[2], 32, axis=1)
    elif case == "repeat":
        rows[10].wrist_frame = 9
    elif case == "late":
        images[6] = 230
    else:
        images[1] = 230
    with pytest.raises(ValueError):
        clip._check_start(SimpleNamespace(get=images.__getitem__), rows, ev)
    assert "partial_start" not in ev


def test_endpoint_lag_uses_previous_sent_not_failed_request():
    prev = dict(command_raw={"J2": 1516})
    failed = dict(follower_raw={"J2": 1568}, requested_raw={"J2": 1513})
    lag = clip._return_lag({"frames": [prev, failed]})
    assert lag["lag"] == 52 and lag["requested"] == 1513
    assert "command_raw" not in failed
    assert clip._return_lag({"frames": [{}, failed]}) is None


@pytest.mark.parametrize("case", ["low", "coverage", "both", "unsafe"])
def test_review_does_not_promote_nonstandard_clips(monkeypatch, case):
    coverage = case in ("coverage", "both")
    full = [] if case == "low" else [
        dict(code="view_coverage" if coverage else "release_failed", detail="全程异常")
    ]
    monkeypatch.setattr(m, "qc_episode", lambda **kw: {"hard_errors": full})
    monkeypatch.setattr(clip, "validate_record", lambda *args: None)
    monkeypatch.setattr(clip, "black_cube", lambda image, **kwargs: None)
    monkeypatch.setattr(clip, "check_wrist", lambda *args: None)
    monkeypatch.setattr(m, "VideoFrames", lambda _: SimpleNamespace(close=lambda: None, get=lambda i: i))
    monkeypatch.setattr(m, "pick_clip_qc", lambda *args: {"hard_errors": []})
    stages = dict(S=0, G=3, L=7, H=14, B=16, R=19, E=25)

    def propose(data, ev, reasons, **kwargs):
        ev.update(S=0, G=3, contact_frame=4, L=7, last_before_transport=14, R=19)
        if case == "coverage":
            raise ValueError("H 未持稳")
        ev.update(H=14, low_handoff={"hold_start": 8}, estimated_height_mm=49,
                  estimated_gap_mm=60, opening_pct=20, preclose_max_pct=20)
        return stages

    monkeypatch.setattr(clip, "propose", propose)
    data = dict(rows=[SimpleNamespace(wrist_frame=i) for i in range(26)], motion={})
    report = clip.analyze(Path("video"), data)
    assert "stages" not in report
    assert report["full_session"]["hard_errors"] == full
    if case == "low":
        assert report["review_segment"]["kind"] == "low_handoff"
        assert report["review_segment"]["end"] == 14
    else:
        assert "review_segment" not in report
    diagnostic = clip.pilot_diagnostic(Path("video"), data, report)
    assert (diagnostic is not None) == (case == "coverage")
