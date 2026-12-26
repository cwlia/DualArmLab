"""方块对边所需的轮廓朝向与六帧一致性，全程使用合成数据。"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.hover_vision import FRAMES, SIDE_MM, Cube, detect, locate, square_yaw
from scripts.DualArmLab.pick.demo import demo_camera, projection
from scripts.DualArmLab.pick.scene import stable_cubes

pytestmark = pytest.mark.hardware


def block(x: float, yaw: float | None = None) -> Cube:
    return Cube(np.array([x, 10.0, 20.0]), np.array([x, 100.0]), 0.5, yaw)


def test_old_cube_without_yaw_keeps_position_only() -> None:
    cube = Cube(np.array([185.0, 0.0, 20.0]), np.array([180.0, 200.0]), 0.7)
    assert cube.yaw_deg is None
    (merged,) = stable_cubes([[cube]] * FRAMES)
    assert merged.yaw_deg is None and merged.fit_px == cube.fit_px
    np.testing.assert_allclose(merged.top_mm, cube.top_mm)


def test_square_yaw_tracks_blocks_across_wrap_and_shuffled_frames() -> None:
    groups = []
    for i, yaw in enumerate([44.0, -44.0, 45.0, -45.0, -46.0, 46.0]):
        row = [block(185.0, yaw), block(245.0, -22.0 + i * 90)]
        groups.append(row if i % 2 == 0 else row[::-1])
    a, b = stable_cubes(groups)
    assert a.yaw_deg == pytest.approx(-45.0)
    assert b.yaw_deg == pytest.approx(-22.0)


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -33.0, 35.0])
def test_bad_yaw_cancels_only_the_orientation(bad: float | None) -> None:
    cube = block(200.0, 44.9)
    (merged,) = stable_cubes([[cube]] * (FRAMES - 1) + [[replace(cube, yaw_deg=bad)]])
    assert merged.yaw_deg is None
    np.testing.assert_allclose(merged.top_mm, cube.top_mm)


def test_one_observation_is_not_a_verified_direction() -> None:
    (merged,) = stable_cubes([[block(200.0, 31.0)]])
    assert merged.yaw_deg is None


@pytest.mark.parametrize("deg", [-44.5, -23.0, 13.5, 31.0, 89.0])
def test_projected_cube_recovers_base_axis_not_pixel_slope(deg: float) -> None:
    camera = demo_camera()
    # 额外绕相机光轴旋转，确保角度在底座坐标系中计算。
    transform = camera.t_base_camera.copy()
    transform[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, 0.52]))[0] @ transform[:3, :3]
    camera = replace(camera, t_base_camera=transform)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * SIDE_MM / 2
    body = np.column_stack([np.tile(corners, (2, 1)), np.repeat([0.0, SIDE_MM], 4)])
    rotation = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(deg)]))[0]
    points = body @ rotation.T + [221.0, -15.0, TABLE_Z]
    frame = np.full((480, 640, 3), 170, dtype=np.uint8)
    hull = cv2.convexHull(np.rint(projection(camera, points)).astype(np.int32))
    cv2.fillConvexPoly(frame, hull, (21, 21, 21))
    hit = detect(camera, frame)
    assert hit.yaw_deg is not None
    assert abs(square_yaw(hit.yaw_deg - deg)) < 3
    merged = locate(camera, [frame] * FRAMES)
    assert merged.yaw_deg == pytest.approx(hit.yaw_deg)
