"""离线截取共用程序交接条件，宽窗只保留复核材料。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip, manual_collect as m, s_handoff
from scripts.DualArmLab.pick.plan import OPEN

pytestmark = pytest.mark.dataset


def test_program_gate_limits():
    assert OPEN == s_handoff.DEFAULT_OPENING
    for gap in (50, 100):
        for opening in (18, 22):
            assert s_handoff.accepts(gap, 28, opening, contact=False)
    for gap, xy, opening in [(49.99, 1, 20), (100.01, 0, 20), (75, 28.01, 20), (75, 0, 17.71),
                             (75, 0, 22.01), (75, np.nan, 20), (75, 0, np.nan)]:
        assert not s_handoff.accepts(gap, xy, opening, contact=False)
    assert not s_handoff.accepts(75, 0, 20, contact=True)
    assert s_handoff.accepts(75, 0, 25, target_opening=24, contact=False)


@pytest.mark.parametrize("pause", [1, 9])
def test_adjacent_descent_between_high_and_low_pauses(pause):
    gap = np.array([102, 102, 98, 87, 75, 72, 64, 55, 43, 43, 0, -8])
    xyz = np.zeros((len(gap), 3))
    xyz[:, 2] = gap + 8
    rows = [SimpleNamespace(state=[0] * 5 + [21]) for _ in gap]
    evidence = {}
    assert clip._match_handoff(rows, xyz, pause, 10, 11, evidence) == 4
    assert evidence == {"s_descent": {"pause": pause, "frame": 4}}
    for k in range(10):
        rows[k].state[-1] = 17.71
    evidence = {}
    assert clip._match_handoff(rows, xyz, pause, 10, 11, evidence) == pause
    assert "s_review" in evidence


def test_nonstandard_start_can_only_be_reviewed(monkeypatch):
    stages = dict(S=0, G=3, L=7, H=14, B=16, R=19, E=25)

    def propose(data, evidence, reasons, **kwargs):
        evidence.update(
            S=0, G=3, contact_frame=4, L=7, H=14, last_before_transport=14, R=19,
            estimated_gap_mm=60, opening_pct=17.71, preclose_max_pct=17.71, estimated_height_mm=84,
            s_review=dict(gap_mm=60, xy_mm=1, opening_pct=17.71),
        )
        return stages

    monkeypatch.setattr(clip, "propose", propose)
    monkeypatch.setattr(clip, "validate_record", lambda *args: None)
    monkeypatch.setattr(clip, "black_cube", lambda *args, **kwargs: None)
    monkeypatch.setattr(clip, "check_wrist", lambda *args: None)
    monkeypatch.setattr(m, "qc_episode", lambda **kw: {"hard_errors": []})
    monkeypatch.setattr(m, "pick_clip_qc", lambda *args: {"hard_errors": []})
    monkeypatch.setattr(m, "VideoFrames", lambda _: SimpleNamespace(close=lambda: None, get=lambda i: i))
    report = clip.analyze(Path("video"), dict(rows=[SimpleNamespace(wrist_frame=i) for i in range(26)], motion={}))
    assert "stages" not in report
    assert report["review_segment"]["stages"] == stages
    assert "17.71" in report["review_notes"][0]
