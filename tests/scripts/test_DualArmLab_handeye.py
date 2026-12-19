# 用途  离线验证腕摄配对、五圆板识别、手眼求解、旧会话及留出验证。
# 环境  仓库根目录，conda activate dualarmlab，需要 pytest 和带 ArUco 的 OpenCV。
# 入口  python -m pytest tests/scripts/test_DualArmLab_handeye.py
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_handeye.py
# 说明  只使用模拟反馈和合成图像，不连接设备或写入现场标定目录。
"""Known geometry only. No camera, robot or user measurements."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts.DualArmLab import pose, so101, vision_calibration, wrist_capture, wrist_pairs
from scripts.DualArmLab.calibration import (
    board,
    capture,
    core,
    field,
    handeye as he,
    handeye_guide,
    synthetic,
    visual,
)


def rigid(angles, translation):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(angles, float))[0]
    result[:3, 3] = translation
    return result


def truth():
    x = rigid([0.08, -0.03, 0.19], [0.035, -0.025, 0.055])
    base = rigid([0, 0, 0.32], [0.2, -0.15, 0.01])
    wrist = []
    tool = []
    for i in range(25):
        b = rigid(
            [0.30 * np.sin(0.9 * i), 0.28 * np.cos(0.8 * i), 0.20 * np.sin(0.37 * i)],
            [0.019 * np.cos(i), 0.012 * np.sin(i), 0.31 + 0.02 * np.sin(0.7 * i)],
        )
        b[:3, :3] = b[:3, :3] @ np.diag([1, -1, -1])
        wrist.append(b)
        tool.append(base @ np.linalg.inv(b) @ np.linalg.inv(x))
    return x, tool, wrist


def fk(t, clock):
    return {
        "version": 1,
        "source": "follower",
        "base_frame": "base_link",
        "tool_frame": "gripper_frame_link",
        "length_unit": "m",
        "arm_id": "test",
        "model_sha256": "model",
        "servo_calibration_sha256": "cal",
        "outside_model": [],
        "t_state_ns": clock,
        "T_base_tool": t.tolist(),
    }


def test_known_transform_and_holdout_separation():
    x, g, c = truth()
    first, report = he.estimate(g, c)
    np.testing.assert_allclose(first, x, atol=1e-9)
    assert report["fit"]["count"] == 20 and report["held_out"]["count"] == 5
    assert report["held_out"]["translation_max_mm"] < 1e-6
    c[-1][0, 3] += 0.012
    second, report = he.estimate(g, c)
    np.testing.assert_allclose(first, second, atol=1e-12)
    assert report["held_out"]["translation_max_mm"] == pytest.approx(12)


def test_degenerate_and_repeated():
    _, g, c = truth()
    with pytest.raises(ValueError, match="20"):
        he.estimate(g[:20], c[:20])
    with pytest.raises(ValueError, match="重复"):
        he.estimate(g[:24] + g[:1], c)
    with pytest.raises(ValueError, match="转动"):
        he.estimate([rigid([0, 0, 0.04 * i], [0, 0, 0.2]) for i in range(25)], c)


@pytest.mark.parametrize(
    "bad",
    [
        {"length_unit": "mm"},
        {"tool_frame": "tcp"},
        {"source": "state"},
        {"outside_model": ["J2"]},
        {"outside_model": ["J4"]},
        {"arm_id": "different"},
        {"t_state_ns": 1},
    ],
)
def test_bad_fk_or_time(bad):
    a = fk(np.eye(4), 1)
    b = {**fk(np.eye(4), 3), **bad}
    with pytest.raises(ValueError):
        he.stationary(a, b, 2)


def test_motion():
    with pytest.raises(ValueError, match="停稳"):
        he.stationary(fk(np.eye(4), 1), fk(rigid([0, 0, 0], [0.01, 0, 0]), 3), 2)


def _camera() -> dict:
    return {
        "camera_role": "wrist",
        "image_size": [640, 480],
        "fourcc": "SYNTHETIC",
        "camera_identity": {"synthetic": "test"},
        "synthetic": True,
        "camera_matrix": [[630.0, 0.0, 320.0], [0.0, 620.0, 240.0], [0.0, 0.0, 1.0]],
        "distortion_coefficients": [0.0] * 5,
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "board_sha256": core.digest(board.BOARD_PATH),
    }


def _window(a: np.ndarray, i: int) -> list[dict]:
    return [
        {**fk(a, i * 1_000_000_000 + j * 10_000_000), "source": "synthetic", "state": [0.0] * 6}
        for j in range(25)
    ]


def _standard_row(a: np.ndarray, i: int) -> dict:
    samples = _window(a, i)
    return {
        **wrist_capture.paired_state(samples, samples[12]["t_state_ns"] - 2_000_000),
        **wrist_pairs.sample_info(i),
        "calibration_id": "SYNTHETIC-01",
        "board_id": board.GEOMETRY["board_id"],
        "camera_id": "synthetic-wrist",
        "fps": 30,
        "fourcc": "SYNTHETIC",
    }


def test_native_collector_writes_nearest_fk_and_guide_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, g, c = truth()
    intr = dict(
        _camera(),
        synthetic=False,
        setup_id="wrist-round",
        camera_identity={"idVendor": "0c45", "idProduct": "6340", "usb_port": "7-1.1"},
    )
    raw = synthetic.render(np.array(intr["camera_matrix"]), np.zeros(5), c[0][:3, :3], c[0][:3, 3] * 1000)
    frame = cv2.cvtColor(raw[:480, :640], cv2.COLOR_GRAY2BGR)
    frame[0, 0] = [18, 54, 110]
    tools = []

    def save(samples: list[dict]) -> str:
        for row in samples:
            row.update(
                source="follower",
                t_position_read_start_ns=row["t_state_ns"] - 15,
                follower_raw={f"J{i}": 2048 for i in range(1, 7)},
            )
        monkeypatch.setattr(pose, "read_window", Mock(side_effect=[samples[:12], samples[13:]]))
        monkeypatch.setattr(
            he, "time", SimpleNamespace(perf_counter_ns=lambda: samples[12]["t_state_ns"] + 3_000_000)
        )
        return he.save_pair(tmp_path, tools, lambda: frame, lambda: samples[12], intr, "mock")

    outside = _window(g[0], 1)
    for row in outside:
        row["outside_model"] = ["J4"]
        row["state"][3] = 97.5
    assert "诊断" in save(outside)
    assert tools == [] and not (tmp_path / "pairs.jsonl").exists()
    folder = tmp_path / "diagnostics" / f"j4_{outside[12]['t_state_ns'] + 3_000_000}"
    diagnostic = wrist_pairs.read_diagnostic(folder)
    assert diagnostic["split"] == "diagnostic" and "sample_id" not in diagnostic
    assert diagnostic["window_outside_model"] == [["J4"]] * len(outside)
    np.testing.assert_array_equal(cv2.imread(str(folder / "wrist.png")), frame)
    with pytest.raises(ValueError, match="模型"):
        he.fk_row(diagnostic)

    # 诊断不占用正式编号。首次读数与最靠近画面的读数略有差异，不能把第一帧当作同步状态。
    samples = _window(g[0], 2)
    samples[0]["T_base_tool"][0][3] += 0.0004
    save(samples)
    rows = wrist_pairs.read_pairs(tmp_path)
    assert len(rows) == 1 and rows[0]["sample_id"] == 1 and rows[0]["delta_ms"] == -3
    assert rows[0]["camera_id"] == he.camera_id(intr) and rows[0]["batch_pending"]
    assert cv2.imread(str(tmp_path / "wrist_0001.png"))[0, 0].tolist() == [18, 54, 110]
    assert not (tmp_path / "P01").exists()
    assert "P01" in handeye_guide.last_quality(tmp_path, 1, intr, rows)
    replayed, _, _ = he.read_pairs(tmp_path, intr, "mock")
    assert len(replayed) == len(tools) == 1
    np.testing.assert_array_equal(replayed[0], g[0])
    np.testing.assert_array_equal(tools[0], g[0])
    with pytest.raises(ValueError, match="内参"):
        he.read_pairs(tmp_path, intr, "other")
    with pytest.raises(ValueError, match="采集不完整"):
        he.deliver(tmp_path, intr, "mock", "top-round")


def test_j4_gui_preview_and_legacy_capture(tmp_path: Path) -> None:
    pytest.importorskip("tkinter")
    from scripts.DualArmLab.calibration import handeye_gui as gui

    panel = Mock(folder=tmp_path, joints=[])
    panel.fk.limits = {"wrist_flex": (-95.0, 95.0)}
    row = {"outside_model": ["J4"], "state": [96.0]}
    panel.sample.return_value = row
    gui.Panel.update_arm(panel)
    assert panel.joints_ok and "诊断" in panel.arm_status.configure.call_args.kwargs["text"]
    assert gui.Panel.checked_sample(panel) is row
    row["outside_model"] = ["J4", "J2"]
    gui.Panel.update_arm(panel)
    assert not panel.joints_ok
    row["outside_model"] = []
    gui.Panel.update_arm(panel)
    assert panel.joints_ok and panel.snap.configure.call_args.kwargs["bg"] == gui.GREEN
    (tmp_path / "P01").mkdir()
    (tmp_path / "P01" / "pair.yaml").touch()
    row["outside_model"] = ["J4"]
    gui.Panel.update_arm(panel)
    assert not panel.joints_ok
    with pytest.raises(ValueError, match="超限"):
        gui.Panel.checked_sample(panel)


def test_shared_manifest_rejects_mismatched_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    intr = _camera()
    row = _standard_row(np.eye(4), 1)
    wrist_capture._save(tmp_path, row, np.zeros((480, 640, 3), dtype=np.uint8))
    path = tmp_path / "pairs.jsonl"
    saved = json.loads(path.read_text())
    monkeypatch.setattr(he, "observe", lambda *_: pytest.fail("不应使用不同配置的图求解"))
    for changes, reason in (
        ({"board_id": "unrelated"}, "board_id"),
        ({"camera_id": "top"}, "camera_id"),
        ({"fourcc": "MJPG"}, "成像模式"),
        ({"printed_center_distance_mm": 8.0}, "尺寸"),
        ({"calibration_id": "another"}, "批次"),
        ({"fit_count": 19}, "拟合组数"),
        ({"batch_pending": True}, "未绑定会话"),
        ({"split": "diagnostic"}, "诊断"),
        ({"window_outside_model": [["J4"]] + [[]] * 24}, "诊断"),
    ):
        path.write_text(json.dumps({**saved, **changes}) + "\n")
        with pytest.raises(ValueError, match=reason):
            he.deliver(tmp_path, intr, "mock", "SYNTHETIC-01")
    (tmp_path / "P01").mkdir()
    (tmp_path / "P01" / "pair.yaml").touch()
    with pytest.raises(ValueError, match="混放"):
        he.read_pairs(tmp_path, intr, "mock")
    assert not list(tmp_path.glob("result-*"))


@pytest.mark.parametrize("layout", ["legacy", "manifest", "old_manifest"])
def test_wrist_handeye_raw_replay_and_main_load(tmp_path, monkeypatch, layout):
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("hardware"))
    x, g, c = truth()
    intr = _camera()
    k, d = np.array(intr["camera_matrix"]), np.array(intr["distortion_coefficients"])
    count = 20 if layout == "old_manifest" else 25
    for i, (a, b) in enumerate(zip(g[:count], c[:count], strict=True), 1):
        raw = synthetic.render(k, d, b[:3, :3], b[:3, 3] * 1000)[:480, :640].copy()
        if layout != "legacy":
            row = _standard_row(a, i)
            if layout == "old_manifest":
                row.pop("fit_count")
                row.update(planned=20, split="fit" if i <= 15 else "validation")
            wrist_capture._save(tmp_path, row, cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB))
            continue
        folder = tmp_path / f"P{i:02d}"
        folder.mkdir()
        capture.save_png(folder / "raw.png", raw)
        t, rms = he.observe(cv2.imread(str(folder / "raw.png")), intr)
        before = fk(a, 3 * i)
        after = fk(a, 3 * i + 2)
        before["source"] = after["source"] = "synthetic"
        core.write_yaml(
            folder / "pair.yaml",
            {
                "id": i,
                "split": "fit" if i <= 20 else "held_out",
                "length_unit": "m",
                "K_sha256": "mock",
                "image_sha256": core.digest(folder / "raw.png"),
                "before": before,
                "after": after,
                "t_image_available_ns": 3 * i + 1,
                "T_wrist_board": t.tolist(),
                "rms_px": rms,
            },
        )
    if layout == "manifest":
        so101.main(["wrist-capture", "--report", str(tmp_path)])
        monkeypatch.setattr(visual, "calibration", lambda *_: (tmp_path, intr, intr, "mock"))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "handeye",
                "solve",
                "--round",
                "1",
                "--pairs-dir",
                str(tmp_path),
                "--calibration-id",
                "SYNTHETIC-01",
            ],
        )
        he.main()
        (out,) = tmp_path.glob("result-*")
    else:
        out = he.deliver(tmp_path, intr, "mock", "SYNTHETIC-01")
    report = core.read_yaml(out / "handeye_errors.yaml")
    assert report["fit"]["count"] == count - 5 and report["held_out"]["count"] == 5
    assert report["held_out"]["rows"][0]["id"] == count - 4
    if layout != "legacy":
        assert report["input_format"] == "pairs.jsonl" and report["inputs"][0]["delta_ms"] == 2
        assert report["inputs"][-1]["split"] == "validation"
    assert report["source"] == "synthetic" and not report["physical_accuracy_verified"]
    sample = Path(__file__).resolve().parents[2] / "examples/DualArmLab/calibration"
    for name in ("top_intrinsics.yaml", "top_to_base.yaml"):
        shutil.copyfile(sample / name, out / name)
    model = vision_calibration.TopCalibration.load(out)
    wrist, actual = vision_calibration.load_wrist(out, model)
    assert wrist.image_wh == (640, 480)
    dist, angle = he.difference(actual, x)
    assert dist < 5 and angle < 1
    assert report["held_out"]["translation_max_mm"] < 5
    png = "P01/raw.png" if layout == "legacy" else "wrist_0001.png"
    (tmp_path / png).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="原图|内容"):
        he.read_pairs(tmp_path, intr, "mock")


def test_wrist_center_and_stability():
    k = np.array([[570.0, 0.0, 320.0], [0.0, 575.0, 240.0], [0.0, 0.0, 1.0]])
    d = np.array([-0.2, 0.05, 0.0, 0.0, 0.0])
    intr = {"image_size": [640, 480], "camera_matrix": k.tolist(), "distortion_coefficients": d.tolist()}
    obj = np.array(
        [[-20.0, -20.0, 0.0], [20.0, -20.0, 0.0], [20.0, 20.0, 0.0], [-20.0, 20.0, 0.0], [0.0, 0.0, 0.0]]
    )
    uv = cv2.projectPoints(obj, np.array([0.5, 0.1, 0.15]), np.array([3.0, 4.0, 250.0]), k, d)[0].reshape(
        -1, 2
    )
    np.testing.assert_allclose(visual.corner_center(uv[:4], intr), uv[4], atol=0.01)
    with pytest.raises(ValueError):
        visual.corner_center(uv[[0, 2, 1, 3]], intr)
    with pytest.raises(ValueError):
        visual.choose([("t", None, {"points": uv})] * 7)


def test_field_rejects_wrong_frame(monkeypatch):
    class Fake:
        def isOpened(self):  # noqa: N802 - OpenCV API
            return True

        def set(self, *args):
            pass

        def read(self):
            return True, np.zeros((1080, 1920, 3), np.uint8)

        def release(self):
            self.released = True

    fake = Fake()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: fake)
    with pytest.raises(ValueError, match="640×480"):
        field.read_stream("fake", count=1)
    assert fake.released


def test_handeye_joint_status() -> None:
    limits = dict.fromkeys(
        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"), (-90, 90)
    )
    row = {"state": [0, -95, 0, 93, 90, 100], "outside_model": ["J2", "J4"]}
    preview = he.joint_status(row, limits)
    assert "J5 +90.00°" in preview and "J6" not in preview and preview.count("超限") == 2
    detail = he.joint_status(row, limits, outside_only=True)
    assert "J2 -95.00°" in detail and "J4 +93.00°" in detail and "J1" not in detail
    assert "[-90.00°, 90.00°]" in detail
