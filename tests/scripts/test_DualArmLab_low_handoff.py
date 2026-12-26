"""低位持稳只供离线复核，保留第一次搬运的原始控制边界。"""

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip, manual_collect as m

pytestmark = pytest.mark.dataset


@pytest.fixture
def lift_then_carry(monkeypatch):
    monkeypatch.setattr(clip, "tool_xyz_mm", lambda seq, **kwargs: np.array([row[:3] for row in seq]))
    frames = []
    for k in range(216):
        # 夹持后停在 49 mm。开始横移后才上升到 90 mm，并在搬运中再次停顿。
        x = float(np.clip(2 * (k - 108), 0, 60))
        z = float(np.interp(k, [20, 40, 60, 80, 130, 138, 150, 166, 176, 190], [83, 0, 0, 37, 37, 78, 78, 5, 5, 90]))
        state = [x, 0, z, 0, 0, 10 if 50 <= k < 173 else 20]
        action = [x, 0, z, 0, 0, 2 if 45 <= k < 169 else 20]
        frames.append(dict(
            t_obs_ns=m.NS + round(k * m.NS / 60), state=state, action=action, write_ok=True,
            j6_state="夹持保持" if 50 <= k < 169 else "自由跟随",
        ))
    views = {cam: [f["t_obs_ns"] for f in frames[::2]] for cam in m.VIEWS}
    motion = dict(frames=frames)
    return dict(rows=m.align_session(views, motion), motion=motion)


def test_low_hold_stops_before_first_carry(lift_then_carry):
    ev = {}
    stages = clip.propose(lift_then_carry, ev, [])
    assert stages["H"] == 54
    assert ev["transport_seq"] == 110 and ev["estimated_height_mm"] == 49
    assert ev["low_handoff"]["first_outside"] > stages["H"]
    rows = lift_then_carry["rows"]
    xyz = np.array([r.state[:3] for r in rows])
    with pytest.raises(ValueError, match="交接高度"):
        clip.handoff(rows, xyz, ev["contact_frame"], stages["L"], stages["H"])


@pytest.mark.parametrize("problem", ["too_low", "still_lifting", "request", "drift", "jaw"])
def test_low_review_preserves_existing_gates(lift_then_carry, problem):
    rows = lift_then_carry["rows"]
    if problem == "too_low":
        for row in rows[38:55]:
            row.state[2] = 27
    elif problem == "still_lifting":
        for k in range(45, 55):
            rows[k].state[2] += k - 45
    elif problem == "request":
        lift_then_carry["motion"]["frames"][103]["action"][2] += 5
    elif problem == "drift":
        rows[36].state[1] = 31
    else:
        rows[51].state[5] += 2
    ev = {}
    with pytest.raises(ValueError, match="H "):
        clip.propose(lift_then_carry, ev, [])
    assert "H" not in ev and "low_handoff" not in ev
