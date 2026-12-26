"""蓝框须按单帧重新拟合，禁止放行未通过色度和几何检查的候选。"""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.pick import scene
from scripts.DualArmLab.pick.demo import demo_camera
from tests.scripts.test_DualArmLab_blue_rim import tray

pytestmark = pytest.mark.dataset


def test_native_refit_rechecks_each_frame(monkeypatch):
    cam, image = demo_camera(), tray()
    fitted = scene.detect_rim(cam, image, 42)
    assert fitted is not None
    # 模拟默认尺度两次未获得角点，第三次仍需当前图像的独立拟合。
    finder = Mock(side_effect=[None, None, fitted.pixels])
    monkeypatch.setattr(scene.positions, "find_rim", finder)
    assert scene.detect_rim(cam, image, 42) is not None
    assert finder.call_count == 3
    assert finder.call_args_list[0].args[2] is not finder.call_args_list[-1].args[2]
    finder.side_effect = [None, None, fitted.pixels]
    image[140:230, 295:345] = 15
    assert scene.detect_rim(cam, image, 42) is None


def test_blue_threshold_on_resampled_corner():
    cam, image = demo_camera(), tray()
    rim = scene.detect_rim(cam, image, 42)
    points = rim.pixels
    t = np.linspace(0.18, 0.82, 32)[:, None]
    edge = points[0] * (1 - t) + points[-1] * t
    x, y = np.rint(edge + 0.07 * (points.mean(0) - edge)).astype(int).T
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (image[:, :, 0] > image[:, :, 1]).astype(np.uint8)
    mask[y[:8], x[:8]] = 0
    assert scene._blue_edges(cam, gray, mask, points, 42, None)[0] is not None
    mask[y[8], x[8]] = 0
    assert scene._blue_edges(cam, gray, mask, points, 42, None) == (None, True)
    mask[y[9], x[9]] = 0
    assert scene._blue_edges(cam, gray, mask, points, 42, None) == (None, False)
