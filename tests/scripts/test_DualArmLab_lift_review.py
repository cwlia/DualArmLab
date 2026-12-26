"""S–H 离线复核。覆盖先抬升调姿、真正搬运、提前松手与状态中断。"""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip, manual_collect as m

pytestmark = pytest.mark.dataset


def lift_path():
    k = np.arange(170)
    z = np.interp(k, [0, 12, 45, 169], [12, 12, 105, 105])
    x = np.interp(k, [0, 83, 138], [0, 0, 150])
    y = np.interp(k, [0, 14, 38, 83, 169], [0, 0, 22, 22, 0])
    xyz = np.column_stack((x, y, z))
    indices = list(range(0, len(k), 2))
    rows = [SimpleNamespace(t_obs_ns=int(i * m.NS / 60), state=[0] * 5 + [10]) for i in indices]
    return rows, xyz[::2].copy(), xyz, indices, 0, 7


def test_first_stable_lift_retains_true_departure():
    args = lift_path()
    pause = clip._lift_pause(*args, 168)
    assert 22 <= pause < 41
    move = clip.transport(args[2], args[3][pause], 168)
    assert move == 84
    out = {}
    h, _ = clip._handoff_at(*args, move, out, review=True)
    assert h == 41 and out["transport_seq"] == 85
    assert "lateral_review" not in out


@pytest.mark.parametrize("fault", ["flat", "slow", "return", "descending", "outside"])
def test_no_recovery_after_transport_or_invalid_lift(fault):
    args = lift_path()
    _, xyz, raw, *_ = args
    if fault in ("flat", "slow"):
        raw[:, 0] = np.interp(np.arange(len(raw)), [0, 6, 42, 83, 138], [0, 0, 19, 19, 150])
        if fault == "flat":
            raw[5:22, 0] = np.linspace(0, 19, 17)
            raw[22:43, 0] = 19
        raw[:45, 2] = 12
    if fault == "return":
        raw[30, 0] = 60
    if fault == "descending":
        xyz[20, 2] = 125
    if fault == "outside":
        xyz[16, 1] = 41
    assert clip._lift_pause(*args, 168) is None


def test_marginal_offset_never_passes_standard():
    args = lift_path()
    args[1][:, 1] *= 1.6
    with pytest.raises(ValueError, match="30 mm"):
        clip._handoff_at(*args, 84, {})
    out = {}
    clip._handoff_at(*args, 84, out, review=True)
    assert out["lateral_review"] == 35.2
    args[1][22, 1] = 40.1
    with pytest.raises(ValueError, match="40 mm"):
        clip._handoff_at(*args, 84, {}, review=True)


@pytest.mark.parametrize("fault", ["none", "actual_open", "request", "interrupted", "failed", "away", "no_open"])
def test_partial_release_needs_continuous_evidence(fault):
    frames = [
        dict(j6_state="夹持保持" if i < 10 else "释放跟随" if i < 60 else "自由跟随",
             write_ok=True, state=[0]*5+[10 if i < 60 else 20], action_sent=[0]*5+[10])
        for i in range(80)
    ]
    jaw = np.interp(np.arange(80), [0, 7, 12, 55, 60], [0, 0, 4, 4, 20])
    if fault == "actual_open":
        frames[26]["state"][5] = 13
    if fault == "request":
        jaw[24] = 11
    if fault == "interrupted":
        frames[26]["j6_state"] = "自由跟随"
    if fault == "failed":
        frames[26]["write_ok"] = False
    if fault == "no_open":
        for f in frames[60:]:
            f["state"][5] = 10
    evidence = {}
    pos = clip._opening_request(frames, jaw, [4, 5, 6, 7, 8, 9], [8, 56], evidence, at_pick=fault != "away")
    assert pos == (56 if fault == "none" else 8)
    assert ("release_review" in evidence) == (fault == "none")


@pytest.mark.parametrize("flag", ["release_review", "lateral_review", "release_alignment"])
def test_review_segments_have_no_acceptable_labels(monkeypatch, tmp_path, flag):
    data = dict(rows=[], views={}, motion={})
    def propose(data, evidence, reasons, **kwargs):
        evidence.update(S=1, G=2, contact_frame=3, L=4, H=15, estimated_gap_mm=66, opening_pct=20,
                        preclose_max_pct=20, estimated_height_mm=100)
        evidence[flag] = dict(follow_seq=5, lag_ms=83.5) if flag == "release_alignment" else 35
        return dict(S=1, G=2, L=4, H=15, B=18, R=22, E=30)
    def quality(*args, **kwargs):
        return dict(hard_errors=[], warnings=[])
    monkeypatch.setattr(clip, "propose", propose)
    monkeypatch.setattr(clip, "validate_record", lambda *a: None)
    monkeypatch.setattr(m, "qc_episode", quality)
    monkeypatch.setattr(m, "pick_clip_qc", quality)
    monkeypatch.setattr(m, "VideoFrames", lambda _: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(clip, "_check_start", lambda *a: None)
    monkeypatch.setattr(clip, "check_wrist", lambda *a: None)
    report = clip.analyze(tmp_path, data)
    assert report["review_segment"]["kind"] == "hold_review"
    assert "stages" not in report and report["reasons"]
