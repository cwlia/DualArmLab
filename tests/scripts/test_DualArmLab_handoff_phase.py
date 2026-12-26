"""离线区分抬升侧偏、首次搬运与搬运途中的停顿。"""

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip

pytestmark = pytest.mark.dataset


def _requests():
    k = np.arange(180)
    x = np.interp(k, [0, 13, 28, 120, 179], [0, 16.3, 12, 12, 0])
    y = np.interp(k, [0, 13, 80, 140], [0, -4, -4, -150])
    z = np.interp(k, [0, 13, 28], [60, 83, 89])
    return np.column_stack((x, y, z))


def test_lift_correction_preserves_first_raw_transport_request():
    request = _requests()
    request[81, 1] = -4.1  # 两个对齐帧之间的第一条小请求
    assert clip.transport(request, 0, len(request)) == 81


@pytest.mark.parametrize("case", ["level", "toward_goal", "no_return", "earlier_motion"])
def test_do_not_skip_transport_before_pause(case):
    request = _requests()
    if case == "level":
        request[:, 2] = 90
    elif case == "toward_goal":
        request[-1, :2] = [150, 0]
    elif case == "no_return":
        request[13:120, 0] = 17
    else:
        request[:9, 2] = 60
    assert clip.transport(request, 0, len(request)) == 1
