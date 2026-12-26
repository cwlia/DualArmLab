"""只读比较主摄外参。对同一像素和原桌面高度计算差值，绝不向规划器提供候选相机。"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..geometry import BASE, numbers, transform
from ..hover_vision import SIDE_MM
from ..interface import read_json

if TYPE_CHECKING:
    from pathlib import Path

    from ..vision_calibration import TopCalibration
    from .scene import Scene


def compare(camera: TopCalibration, scene: Scene, path: Path, top_digest: str) -> dict:
    """只生成毫米差报告，固定同一桌面模型。差值不等于实际定位误差。"""
    data = read_json(path)
    k = camera.intrinsics
    top = data["top"]
    if (
        data.get("status") != "diagnostic_only"
        or data.get("allowed_for_motion") is not False
        or data.get("length_unit") != "m"
        or data.get("base_frame") != BASE
        or data.get("pixel_space") != "raw"
        or data.get("image_wh") != list(k.image_wh)
        or data["source_sha256"].get("top_C01") != top_digest
        or not np.allclose(numbers(top["K"], (3, 3), "K"), k.matrix, rtol=0, atol=1e-8)
        or not np.allclose(numbers(top["D"], k.distortion.shape, "D"), k.distortion, rtol=0, atol=1e-8)
    ):
        raise ValueError("复核包的用途、单位或主摄内参与本工位不符")
    points = [(f"block_{i}", c.pixel, SIDE_MM) for i, c in enumerate(scene.outside, 1)]
    if scene.rim is not None:
        points.append(("rim_mean_pixel", scene.rim.pixels.mean(axis=0), scene.rim.height_mm))

    def xy(model: TopCalibration, pixel: np.ndarray, height: float) -> np.ndarray:
        return model.pixel_to_base(pixel, height_mm=height, image_wh=k.image_wh)[:2] * 1000

    alternatives = {}
    for name, candidate in data["alternatives"].items():
        matrix = transform(candidate["T_base_camera"], "T_base_camera")
        board = transform(candidate["T_base_board"], "T_base_board")
        if not np.allclose(
            matrix @ transform(top["T_camera_board"], "T_camera_board"), board, rtol=0, atol=1e-5
        ):
            raise ValueError("复核包主摄到标定板变换不一致")
        review = replace(camera, intrinsics=replace(k, source="diagnostic_only"), t_base_camera=matrix)
        offsets = {}
        for label, pixel, height in points:
            diff = xy(review, pixel, height) - xy(camera, pixel, height)
            offsets[label] = {
                "pixel": pixel.tolist(),
                "delta_xy_mm": diff.tolist(),
                "distance_mm": float(np.linalg.norm(diff)),
            }
        alternatives[name] = offsets
    if not alternatives:
        raise ValueError("复核包无候选外参")
    return {
        "allowed_for_motion": False,
        "reference_id": k.calibration_id,
        "review_id": data["calibration_id"],
        "table_z_mm": camera.table_d_m * 1000,
        "alternatives": alternatives,
    }
