"""联合结构证据单测。仅用合成轮廓，不连接相机或机械臂。"""

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.pick.self_parts import self_boxes

pytestmark = pytest.mark.dataset


def fixture_image(fault=None):
    image = np.full((480, 640, 3), 180, np.uint8)
    if fault != "no_plate":
        for y, row in [(80, [-13, 0, 13]), (98, [-19, -6, 7, 20])]:
            for x in row:
                cv2.circle(image, (250 + x, y), 3, (30, 30, 30), -1)
    offset = -65 if fault == "misaligned" else 0
    if fault != "no_board":
        patch = image[286:331, 228 + offset : 273 + offset]
        patch[:] = 24
        if fault != "solid_block":
            for y in [5, 13, 21, 29, 37]:
                for x in [5, 13, 21, 29, 37]:
                    patch[y-3:y+2, x-2:x+3] = 125
            if fault == "blocked":
                patch[8:36, 8:36] = 18
            if fault == "touching":
                image[295:323, 270:300] = 24
    if fault != "no_arm":
        shape = np.array([(162, 195), (169, 188), (175, 192), (175, 232), (170, 237), (162, 229)])
        cv2.fillConvexPoly(image, shape, (25, 25, 25))
        if fault == "wider":
            image[190:218, 152:181] = 25
    # 独立方块即使靠近腕摄也必须保留。
    image[286:313, 196:223] = 21
    return image


def boxes(image):
    dark = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 60).astype(np.uint8)
    return {cv2.boundingRect(c) for c in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cv2.contourArea(c) >= 270}


@pytest.mark.parametrize("shift", [(0, 0), (90, 53)])
def test_unique_arm_only(shift):
    image = np.roll(fixture_image(), shift, axis=(1, 0))
    candidates = boxes(image)
    matches = self_boxes(image, candidates)
    assert len(matches) == 2
    assert candidates - matches == {(196 + shift[0], 286 + shift[1], 27, 27)}
    assert not self_boxes(image, {next(iter(matches))})


@pytest.mark.parametrize("fault", [
    "no_plate", "no_arm", "no_board", "misaligned", "solid_block", "touching", "blocked", "wider",
])
def test_never_suppress_ambiguous_parts(fault):
    image = fixture_image(fault)
    assert not self_boxes(image, boxes(image))


def test_rotated_assembly_and_duplicate():
    image = fixture_image()
    rotated = cv2.warpAffine(image, cv2.getRotationMatrix2D((250, 200), 90, 1),
                             (640, 480), borderValue=(180, 180, 180))
    assert len(self_boxes(rotated, boxes(rotated))) == 2
    duplicate = np.minimum(image, np.roll(image, 300, axis=1))
    assert not self_boxes(duplicate, boxes(duplicate))
