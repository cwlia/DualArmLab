"""框口已知时，暗蓝盒底、真实占用和边界不确定性须分开处理。"""

from dataclasses import replace

import numpy as np
import pytest

from scripts.DualArmLab.pick import interior
from scripts.DualArmLab.pick.scene import Rim
from scripts.DualArmLab.vision_calibration import Intrinsics, TopCalibration

pytestmark = pytest.mark.dataset

BLUE = (73, 28, 24)
WHITE = (220, 220, 220)
BLACK = (26, 20, 18)


@pytest.fixture
def setup():
    matrix = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1.0]])
    top = Intrinsics("test", "top", "synthetic", matrix, np.zeros(5))
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.4
    camera = TopCalibration(top, pose, np.array([0.0, 0.0, 1.0]), 0.0, None)
    pixels = np.array([[240, 170], [400, 170], [400, 310], [240, 310]], float)
    xy = np.array([camera.pixel_to_base(p, height_mm=40, image_wh=(640, 480))[:2] * 1000 for p in pixels])
    image = np.full((480, 640, 3), 220, dtype=np.uint8)
    image[170:311, 240:401] = BLUE
    return camera, image, Rim(pixels, xy, 40, blue=True)


@pytest.mark.parametrize("floor", [BLUE, WHITE])
def test_empty_then_black_cube(setup, floor):
    camera, image, rim = setup
    image[170:311, 240:401] = floor
    rim = replace(rim, blue=floor == BLUE)
    assert interior.inspect(camera, image, rim, []) == ([], ())
    image[227:254, 307:334] = BLACK
    original = image.copy()
    cubes, unknown = interior.inspect(camera, image, rim, [])
    assert len(cubes) == 1 and not unknown
    assert interior.inspect(camera, image, rim, cubes) == ([], ())
    np.testing.assert_array_equal(original, image)


@pytest.mark.parametrize("left, color", [(240, BLACK), (307, (70, 70, 70))])
def test_edge_or_weak_contrast_is_unresolved(setup, left, color):
    camera, image, rim = setup
    image[227:254, left : left + 27] = color
    cubes, unknown = interior.inspect(camera, image, rim, [])
    assert not cubes and unknown


def test_dark_low_chroma_floor_cannot_be_declared_clear(setup):
    camera, image, rim = setup
    image[170:311, 240:401] = (25, 10, 10)
    cubes, unknown = interior.inspect(camera, image, rim, [])
    assert not cubes and unknown


def test_blue_object_on_white_is_not_suppressed(setup):
    camera, image, rim = setup
    image[170:311, 240:401] = WHITE
    image[227:254, 307:334] = BLUE
    cubes, unknown = interior.inspect(camera, image, rim, [])
    assert len(cubes) == 1 and not unknown
