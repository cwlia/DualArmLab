"""接近段的复核起点和松爪量化平台，仅使用模拟日志。"""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip, manual_collect as m

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("fault", ["none", "reopen", "rise", "away", "hidden", "missing", "valid"])
def test_prefer_visible_higher_review_window(monkeypatch, tmp_path, fault):
    xyz = np.zeros((10, 3))
    xyz[:, 2] = [57, 57, 57, 55, 42, 37, 34, 34, 10, 0]
    rows = [SimpleNamespace(state=[0] * 5 + [20], wrist_frame=i) for i in range(10)]
    if fault == "reopen":
        rows[4].state[-1] = 23
    if fault == "rise":
        xyz[4, 2] = 35
    if fault == "away":
        xyz[4, 0] = 29
    if fault == "missing":
        xyz[4, 2] = np.nan
    if fault == "valid":
        xyz[0, 2] = 83
    seen = []

    def cube(image, *, single):
        assert single
        seen.append(image)
        if fault == "hidden":
            raise ValueError("未看清目标")

    monkeypatch.setattr(clip, "black_cube", cube)
    monkeypatch.setattr(m, "VideoFrames", lambda _: SimpleNamespace(close=lambda: None, get=lambda k: k))
    ev = {}
    actual = clip._match_handoff(rows, xyz, 7, 8, 9, ev, video=tmp_path)
    assert seen == sorted(seen)
    assert actual == {"none": 2, "valid": 0}.get(fault, 7)
    assert ("s_review" in ev) == (fault != "valid")
    assert ("s_descent_review" in ev) == (fault == "none")


@pytest.mark.parametrize("fault", [
    "none", "failed", "loss", "jump", "command", "reverse", "threshold", "at_pick",
    "no_open", "slow", "contact", "late", "missing_time",
])
def test_release_follow_before_sustained_open(fault):
    jaw = np.array([4.9, 5.1, 5.6, 5.85, 5.95, 5.95, 5.95, 5.95, 6., 6.3, 7., 8., 10., 12., 15., 17.])
    frames = [
        dict(j6_state="夹持保持" if i < 4 else "释放跟随" if i < 13 else "自由跟随",
             write_ok=True, state=[0]*5+[10 if i < 14 else 13], action_sent=[0]*5+[10.6],
             j6_contact_raw=1884 if i < 13 else None, t_obs_ns=i*16_700_000)
        for i in range(len(jaw))
    ]
    if fault == "failed":
        frames[7]["write_ok"] = False
    if fault == "loss":
        frames[5]["j6_state"] = "自由跟随"
    if fault == "jump":
        frames[6]["state"][5] = 13
    if fault == "command":
        frames[7]["action_sent"][5] = 15
    if fault == "reverse":
        jaw[7] = 5.6
    if fault == "threshold":
        jaw[0] = 5.05
    if fault == "no_open":
        frames[14]["state"][5] = frames[15]["state"][5] = 10
    if fault == "slow":
        for f in frames:
            f["t_obs_ns"] *= 2
    if fault == "contact":
        frames[6]["j6_contact_raw"] = None
    if fault == "missing_time":
        del frames[7]["t_obs_ns"]
    ev = {}
    first = 11 if fault == "late" else 9
    k = clip._opening_request(frames, jaw, list(range(4)), [first], ev, at_pick=fault == "at_pick")
    assert k == (4 if fault == "none" else first)
    if fault == "none":
        assert ev == {"release_alignment": dict(follow_seq=5, sustained_seq=10, lag_ms=83.5)}
    else:
        assert not ev
