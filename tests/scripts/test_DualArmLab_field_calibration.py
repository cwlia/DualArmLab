# 用途  离线验证 J4 追溯、独立角度和 XYZ 验证、腕摄帧配对与交接检查。
# 环境  在仓库根目录激活 dualarmlab，安装项目测试依赖与 kinematics。
# 入口  用 pytest 运行本文件，模拟串口入口测试另见 test_DualArmLab_so101.py。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_field_calibration.py
# 说明  只用合成数据和临时文件，不连接相机、串口，不修改个人校准。
"""Regression tests for SO-101 static measurements and wrist handoff."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from scripts.DualArmLab import fk_check, pose, so101, wrist_capture, wrist_pairs
from scripts.DualArmLab.calibration import board, core, handeye

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/DualArmLab/calibration"


@pytest.fixture
def fk() -> pose.FollowerFK:
    pytest.importorskip("placo")
    return pose.FollowerFK()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")


def test_j3_candidate_preserves_feedback_and_limits(
    fk: pose.FollowerFK, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["pose", "--state", "0", "0", "40", "10", "0", "25", "--json"]
    so101.main(args)
    original = json.loads(capsys.readouterr().out)
    assert "j3_candidate" not in original
    so101.main([*args, "--j3-offset-deg", "-6.2"])
    result = json.loads(capsys.readouterr().out)
    alt = result.pop("j3_candidate")
    assert result == original
    assert alt["allowed_for_motion"] is False and alt["status"] == "diagnostic_only"
    expected = fk.compute([0, 0, 33.8, 10, 0, 25])
    assert alt["model_state"] == expected["state"]
    np.testing.assert_allclose(alt["T_base_tool"], expected["T_base_tool"])
    for bad in ({"j3_candidate": alt}, {"model_sha256": "other"}, {"T_base_tool": alt["T_base_tool"]}):
        with pytest.raises(ValueError):
            fk.j3_candidate({**original, **bad}, -6.2)
    with pytest.raises(ValueError, match="原始反馈超出"):
        fk.j3_candidate(fk.compute([0, 0, -100, 0, 0, 0]), 6.2)
    row = fk.compute([0, 0, -90.5, 0, 0, 0])
    row["window_state"] = [row["state"], [0, 0, -90.75, 0, 0, 0]]
    with pytest.raises(ValueError, match="候选角度超出"):
        fk.j3_candidate(row, -6.2)
    for extra in (["--j3-offset-deg", "nan"], ["--j3-offset-deg", "-6.2", "--tcp", "unused.yaml"]):
        with pytest.raises(SystemExit):
            so101.main([*args, *extra])
        assert "J3 候选偏差" in capsys.readouterr().err


def test_j3_wrist_replay_is_diagnostic_only(
    fk: pose.FollowerFK, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    intr = {
        "camera_role": "wrist",
        "camera_identity": {"idVendor": "v", "idProduct": "p", "serial": "test"},
        "synthetic": False,
        "image_size": [640, 480],
        "fourcc": "YUYV",
        "camera_matrix": np.eye(3),
        "distortion_coefficients": [0.0] * 5,
        "board_sha256": "board",
    }
    with pytest.raises(ValueError, match="pairs.jsonl"):
        handeye.deliver(tmp_path, intr, "mock", "batch", j3_offset_deg=-6.2)
    (tmp_path / "pairs.jsonl").touch()
    with pytest.raises(ValueError, match="实测配对"):
        handeye.deliver(tmp_path, {**intr, "synthetic": True}, "mock", "batch", j3_offset_deg=-6.2)

    # 由已知手眼变换和修正角生成板位姿。清单仍保存未修正的原始读数与 FK。
    camera = np.eye(4)
    camera[:3, 3] = [0.01, 0.04, -0.08]
    target = np.eye(4)
    target[:3, 3] = [0.3, 0.0, -0.15]
    states = [(0, 30, 0), (10, 25, 25), (-15, 35, 12), (2, 45, -15), (5, 29, 8)]
    pairs = []
    for i, (pan, elbow, roll) in enumerate(states, 1):
        row = fk.compute(
            [pan, 5, elbow, 30, roll, 25],
            source="follower",
            t_state_ns=i,
            arm_id="arm",
            servo_calibration_sha256="servo",
        )
        row.update(
            sample_id=i,
            planned=len(states),
            split="fit" if i < len(states) else "validation",
            image_file=f"{i}.png",
            image_sha256=str(i),
            t_image_available_ns=i,
            delta_ms=0,
            camera_id=handeye.camera_id(intr),
            board_id=board.GEOMETRY["board_id"],
            image_wh=intr["image_size"],
            fourcc=intr["fourcc"],
            calibration_id="batch",
        )
        model = fk.compute([pan, 5, elbow - 6.2, 30, roll, 25])
        pairs.append((row, np.linalg.inv(model["T_base_tool"] @ camera) @ target, str(i)))
    monkeypatch.setattr(wrist_pairs, "iter_pairs", lambda _: iter(pairs))
    monkeypatch.setattr(handeye, "observe", lambda image, _: (image, 0.0))
    dest = handeye.deliver(tmp_path, intr, "mock", "batch", j3_offset_deg=-6.2)
    assert dest.name.startswith("candidate-")
    assert list(dest.iterdir()) == [dest / "j3_handeye.yaml"]
    report = core.read_yaml(dest / "j3_handeye.yaml")
    assert report["allowed_for_motion"] is False and report["physical_accuracy_verified"] is False
    assert report["j3_offset_deg"] == -6.2 and report["fit"]["count"] == 4
    assert report["held_out"]["count"] == 1 and report["held_out"]["translation_rms_mm"] < 1e-6
    np.testing.assert_allclose(report["T_tool_wrist"], camera, atol=1e-9)
    assert [row["state"][2] for row, _, _ in pairs] == [item[1] for item in states]


def test_log_j4_uses_feedback_tracks_runs_and_invalid_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "log.jsonl"
    rows = []
    for index, angle in enumerate([10, 96.2, 97, 0, -96.5, 0, 0], 1):
        state = [0, 0, 0, angle, 0, 40]
        row = {
            "event": "frame",
            "seq": index,
            "action": [0] * 6,
            "command": {"J4": -100},
            "follower_raw": {"J4": 2000 + index},
        }
        if index == 2:
            row["follower"] = {f"J{k}": x for k, x in enumerate(state, 1)}
        elif index != 6:
            row["state"] = state
        if index == 7:
            row["status"] = {"J4": 1}
        rows.append(row)
    write_rows(path, [{"event": "start"}, *rows])
    so101.main(["fk-check", "--motion-log", str(path), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["j4_outside_seq"] == [[2, 3], [5, 5]]
    assert report["j4_range_deg"] == [-96.5, 97]
    assert report["j4_max_excess_deg"] == pytest.approx(2, abs=0.001)
    assert report["count"] == 5 and report["outside_by_joint"]["J4"] == 3
    assert report["invalid_status"] == report["missing_state"] == 1
    assert report["j4_outside_raw_range"] == [2002, 2005]
    write_rows(path, [rows[1], rows[1]])
    with pytest.raises(ValueError, match="seq"):
        fk_check.motion_report(path)
    write_rows(path, [rows[5]])
    with pytest.raises(ValueError, match="没有可核对"):
        fk_check.motion_report(path)


def test_j4_axis_rotates_tool_and_keeps_original_angle(fk: pose.FollowerFK) -> None:
    # J4 正转时工具绕其 Z 轴转动。半径来自下游固定几何，能发现截断或错误角度单位。
    xyz = []
    for angle in (0, 45, 96.17582):
        row = fk.compute([10, -15, 20, angle, 0, 25])
        xyz.append(np.asarray(row["T_base_tool"])[:3, 3])
        assert np.linalg.norm(xyz[-1] - xyz[0]) * 1000 == pytest.approx(
            2 * 159.4233273 * np.sin(np.radians(angle / 2)), abs=1e-6
        )
    assert row["outside_model"] == ["J4"] and row["state"][3] == 96.17582


def test_recompute_angles_and_verify_identity(
    fk: pose.FollowerFK, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "j4.jsonl"
    rows = []
    for i, q in enumerate([-30, 0, 30], 1):
        r = fk.compute([0, 0, 0, q + 1.25, 0, 40], source="synthetic")
        r.update(sample_id=i, planned=3, point_id=f"A{i}", reference_method="synthetic", j4_ref_deg=q)
        rows.append(r)
    write_rows(path, rows)
    cmd = ["fk-check", "--samples", str(path), "--json"]
    so101.main([*cmd, "--max-error-deg", "2"])
    out = json.loads(capsys.readouterr().out)
    assert out["slope"] == pytest.approx(1) and out["bias_deg"] == pytest.approx(1.25)
    assert out["within_limit"] and out["source"] == "synthetic"
    with pytest.raises(SystemExit, match="1"):
        so101.main([*cmd, "--max-error-deg", "1"])
    assert not json.loads(capsys.readouterr().out)["within_limit"]
    write_rows(path, rows[:-1])
    with pytest.raises(SystemExit, match="1"):
        so101.main(cmd)
    assert "未完成" in capsys.readouterr().err
    rows[-1]["arm_id"] = "other"
    write_rows(path, rows)
    with pytest.raises(ValueError, match="混用"):
        fk_check.field_report(fk, path, None)


def test_probe_error_is_3d_in_base_and_not_cached(
    fk: pose.FollowerFK, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cal = pose.calibrate_tool(pose._sample_rows(fk, EXAMPLES / "pivot.jsonl"), "probe", 2.0)
    probe = tmp_path / "probe.yaml"
    probe.write_text(yaml.safe_dump(cal))
    path = tmp_path / "xyz.jsonl"
    row = fk.compute([5, -15, 12, 27, 3, 40], source="synthetic")
    p = np.array(pose.apply_offset(row, cal)["T_base_probe"])[:3, 3] * 1000
    row.update(
        sample_id=1,
        planned=1,
        point_id="A",
        reference_method="synthetic",
        reference_mm=(p - [0.3, -0.4, 1.2]).tolist(),
        tool_offset_id=cal["tool_offset_id"],
        T_base_tool=np.eye(4).tolist(),
    )
    write_rows(path, [row])
    args = ["fk-check", "--samples", str(path), "--probe", str(probe), "--json"]
    with pytest.raises(SystemExit, match="1"):
        so101.main([*args, "--max-error-mm", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["max_error"] == pytest.approx(1.3) and not result["within_limit"]
    np.testing.assert_allclose(result["rows"][0]["delta_mm"], [0.3, -0.4, 1.2])
    with pytest.raises(ValueError, match="探针"):
        fk_check.field_report(fk, path, None)
    row["state"][3] = 96.0
    write_rows(path, [row])
    with pytest.raises(ValueError, match="模型"):
        fk_check.field_report(fk, path, cal)


@pytest.mark.parametrize(
    ("table", "xyz"), [("j4_reference_template.csv", False), ("fk_reference_template.csv", True)]
)
def test_blank_references_fail_before_hardware(table: str, xyz: bool) -> None:
    with pytest.raises(ValueError, match="第 2 行"):
        fk_check._references(EXAMPLES / table, xyz)


def test_repeated_reference_points(tmp_path: Path) -> None:
    path = tmp_path / "angles.csv"
    path.write_text("point_id,reference_method,j4_ref_deg\nA,jig,0\nA,jig,10\n")
    with pytest.raises(ValueError, match="独立参考值"):
        fk_check._references(path, False)
    rows = [{"point_id": "A", "j4_ref_deg": 0, "j4_deg": q} for q in (-1, 0, 1)]
    assert fk_check._repeatability(rows, False)["A"] == {"count": 3, "max_radius": 1.0}
    xyz = [{"point_id": "B", "reference_mm": [0, 0, 0], "probe_mm": p} for p in ([0, 0, 0], [0, 3, 4])]
    assert fk_check._repeatability(xyz, True)["B"]["max_radius"] == pytest.approx(2.5)


def test_pivot_retries_motion_opening_and_out_of_model(monkeypatch: pytest.MonkeyPatch) -> None:
    row = {"state": [0.0, 0.0, 0.0, 0.0, 0.0, 40.0], "outside_model": []}
    readings = [
        [row, row, {**row, "outside_model": ["J4"]}],
        [row, row, {**row, "state": [0.0, 0.0, 0.0, 1.0, 0.0, 40.0]}],
        [row, row, {**row, "state": [0.0, 0.0, 0.0, 0.0, 0.0, 45.0]}],
        [row, row, row],
    ]
    monkeypatch.setattr(pose, "read_follower", Mock(return_value=nullcontext(Mock())))
    monkeypatch.setattr(pose, "read_window", Mock(side_effect=readings))
    monkeypatch.setattr("builtins.input", Mock(side_effect=["", "", "", "", "done"]))
    assert pose._collect(Mock(), 2.0) == [row]


def test_wrist_window_enter_escape_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Mock()
    bindings = {}
    root.bind.side_effect = bindings.__setitem__
    keys = iter(["<Return>", "<Escape>"])
    root.update.side_effect = lambda: bindings[next(keys)](None)
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(Tk=lambda: root, Label=Mock()))
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=Mock(), ImageTk=Mock()))
    monkeypatch.setattr(wrist_capture, "_snapshot", Mock(return_value=(1, object())))
    monkeypatch.setattr(wrist_capture, "time", SimpleNamespace(sleep=Mock()))
    with wrist_capture._triggers(Mock(), preview=True) as trigger:
        assert trigger("fit")
        assert not trigger("validation")
    root.destroy.assert_called_once()


@pytest.mark.parametrize(
    "args",
    [
        ["fk-check", "--motion-log", "no.jsonl", "--max-error-deg", "1"],
        ["fk-check", "--samples", "no.jsonl", "--max-error-mm", "1"],
        ["fk-check", "--samples", "no.jsonl", "--max-error-deg", "nan"],
        ["wrist-capture", "--camera-id", "wrist", "--board-id", "v1", "--count", "0"],
        ["wrist-capture", "--report", ".", "--no-preview"],
        ["wrist-capture", "--camera-id", "wrist", "--board-id", "b", "--calibration-id", ".."],
        ["wrist-capture", "--camera-id", "wrist", "--board-id", "b", "--max-skew-ms", "nan"],
        ["wrist-capture", "--camera-id", "wrist"],
    ],
)
def test_bad_args_do_not_open_devices(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pose, "read_follower", Mock(side_effect=AssertionError("unexpected serial access")))
    with pytest.raises(SystemExit, match="1"):
        so101.main(args)


def test_timing_nearest_sign_and_ties() -> None:
    times = [t * 1_000_000 for t in range(1000, 1230, 10)]
    for t, nearest, d in [(1095, 1090, -5), (1096, 1100, 4), (1100, 1100, 0)]:
        i, data = wrist_pairs.timing(t * 1_000_000, times, 20)
        assert data["delta_ms"] == d and times[i] == data["t_state_ns"] == nearest * 1_000_000
        assert data["t_before_ns"] <= t * 1_000_000 <= data["t_after_ns"]
    with pytest.raises(ValueError, match="陈旧"):
        wrist_pairs.timing(980_000_000, times, 20)
    with pytest.raises(ValueError, match="间隔"):
        wrist_pairs.timing(1_099_000_000, [times[0], times[10], times[-1]], 20)
    with pytest.raises(ValueError, match="递增"):
        wrist_pairs.timing(1_100_000_000, times + [times[-1]], 20)


@pytest.mark.parametrize("fault", ["none", "outside", "moving", "old", "timeout", "shape", "io"])
def test_bracket_image_and_state(fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    times = [i * 1_000_000 for i in range(1000, 1260, 10)]
    data = [
        {"t_state_ns": t, "state": [0.0] * 6, "outside_model": [], "T_base_tool": [i]}
        for i, t in enumerate(times)
    ]
    cam = SimpleNamespace(
        frame_lock=Lock(), latest_timestamp=1.109, latest_frame=np.zeros((480, 640, 3), np.uint8)
    )
    monkeypatch.setattr(wrist_capture, "time", SimpleNamespace(perf_counter=lambda: 1.122))
    if fault == "outside":
        data[2]["outside_model"] = ["J4"]
    if fault == "moving":
        data[-1]["state"][4] = 0.6
    if fault == "old":
        cam.latest_timestamp = 0.98
    if fault == "timeout":
        cam.latest_timestamp = 0.01
    if fault == "shape":
        cam.latest_frame = cam.latest_frame[::2]
    window = Mock(side_effect=[data[:13], OSError("serial") if fault == "io" else data[13:]])
    monkeypatch.setattr(pose, "read_window", window)
    if fault != "none":
        error = {"shape": ValueError, "io": OSError, "timeout": RuntimeError}.get(
            fault, pose.UnstableSampleError
        )
        with pytest.raises(error):
            wrist_capture.capture_pair(cam, Mock(), 20)
    else:
        row, rgb = wrist_capture.capture_pair(cam, Mock(), 20)
        assert row["T_base_tool"] == [11] and row["delta_ms"] == 1
        cam.latest_frame[:] = 255
        assert not rgb.any()


def test_j4_diagnostic_window_rechecks_motion_other_axes_and_time() -> None:
    rows = [
        {"state": [0, 0, 0, -96, 0, 50], "outside_model": ["J4"], "t_state_ns": i * 10_000_000}
        for i in range(1, 22)
    ]
    stamp = rows[10]["t_state_ns"]
    with pytest.raises(pose.UnstableSampleError, match="50 ms"):
        wrist_capture.paired_state(rows, rows[0]["t_state_ns"], diagnose_j4=True)
    rows[0]["outside_model"] = ["J2", "J4"]
    with pytest.raises(pose.UnstableSampleError, match="J2"):
        wrist_capture.paired_state(rows, stamp, diagnose_j4=True)
    rows[0]["outside_model"] = ["J4"]
    rows[-1]["state"][3] -= 1
    with pytest.raises(pose.UnstableSampleError, match="静止"):
        wrist_capture.paired_state(rows, stamp, diagnose_j4=True)


def test_j4_diagnostic_at_window_edge_and_formal_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fk: pose.FollowerFK
) -> None:
    from scripts.DualArmLab import record_video

    # 模拟两次回车。第一组仅最早的读数超出 URDF，第二组在范围内。
    def sample(i: int) -> dict:
        return fk.compute(
            [0, 0, 0, 95.1 if i == 0 else 94.9, 0, 50],
            t_state_ns=1_000_000_000 + i * 10_000_000,
            source="synthetic",
            arm_id="mock",
            servo_calibration_sha256="mock",
        )

    rows = [sample(i) for i in range(52)]
    windows = [rows[i : i + 13] for i in range(0, len(rows), 13)]
    monkeypatch.setattr(pose, "read_window", Mock(side_effect=windows))
    monkeypatch.setattr(pose, "read_follower", Mock(return_value=nullcontext(Mock())))
    spec = SimpleNamespace(width=640, height=480, rotation=0, fps=30, fourcc="MJPG")
    monkeypatch.setattr(record_video, "camera_specs", Mock(return_value={"wrist": spec}))
    monkeypatch.setattr(record_video, "open_cameras", Mock(return_value=nullcontext({"wrist": Mock()})))
    rgb = np.full((480, 640, 3), [255, 1, 24], np.uint8)
    frames = [(rows[i]["t_state_ns"], rgb) for i in (10, 36)]
    monkeypatch.setattr(wrist_capture, "_snapshot", Mock(side_effect=frames))
    folder = tmp_path / "W01"
    prompts = Mock(side_effect=["", ""])
    monkeypatch.setattr("builtins.input", prompts)
    so101.main(
        [
            "wrist-capture",
            "--output-dir",
            str(folder),
            "--camera-id",
            "W",
            "--board-id",
            "B",
            "--no-preview",
            "--count",
            "1",
        ]
    )
    assert all("[1/1" in call.args[0] for call in prompts.call_args_list)
    assert "J4 诊断 1 组" in capsys.readouterr().out
    (formal,) = wrist_pairs.read_pairs(folder)
    assert formal["sample_id"] == 1 and formal["t_state_ns"] == frames[1][0]
    path = folder / "diagnostics" / f"j4_{frames[0][0]}"
    row = wrist_pairs.read_diagnostic(path)
    assert row["outside_model"] == [] and row["window_outside_model"] == [["J4"]] + [[]] * 25
    assert row["window_state"][0][3] == 95.1 and row["state"][3] == 94.9
    assert cv2.imread(str(path / "wrist.png"))[0, 0].tolist() == [24, 1, 255]
    with pytest.raises(ValueError, match="诊断"):
        wrist_capture.save_pair(folder, row, rgb)
    # 只剩诊断记录时不得报采集成功。诊断损坏也能单独定位。
    (folder / "pairs.jsonl").rename(tmp_path / "formal.jsonl")
    with pytest.raises(ValueError, match="正式配对 0"):
        wrist_pairs.report(folder)
    (path / "wrist.png").write_bytes(b"bad")
    with pytest.raises(ValueError, match="诊断记录无效"):
        wrist_pairs.report(folder)


def test_static_pair_handoff_and_corruption(tmp_path: Path) -> None:
    times = [i * 1_000_000 for i in range(1000, 1230, 10)]
    _, sync = wrist_pairs.timing(1_104_000_000, times, 20)
    row = dict(
        **sync,
        window_ns=times,
        window_state=[[0.0] * 6] * len(times),
        sample_id=1,
        planned=1,
        split="fit",
        version=1,
        base_frame="base_link",
        tool_frame="gripper_frame_link",
        length_unit="m",
        camera="wrist",
        camera_id="camera1",
        calibration_id="C01",
        board_id="fixture",
        arm_id="fixture",
        servo_calibration_sha256="synthetic",
        model_sha256="synthetic",
        source="synthetic",
        outside_model=[],
        image_wh=[640, 480],
        spread_deg=[0.0] * 5,
        state=[0.0] * 6,
        pixel_space="raw",
        clock="perf_counter_ns",
        T_base_tool=np.eye(4).tolist(),
    )
    rgb = np.full((480, 640, 3), [255, 1, 24], np.uint8)
    wrist_capture._save(tmp_path, row, rgb)
    so101.main(["wrist-capture", "--report", str(tmp_path)])
    (saved,) = wrist_pairs.read_pairs(tmp_path)
    png = tmp_path / saved["image_file"]
    assert cv2.imread(str(png))[0, 0].tolist() == [24, 1, 255]
    with pytest.raises(FileExistsError):
        wrist_capture._save(tmp_path, row, rgb)
    manifest = tmp_path / "pairs.jsonl"
    for bad in (
        {"t_state_ns": 42},
        {"clock": "wall"},
        {"sample_id": 2},
        {"tool_frame": "tcp"},
        {"outside_model": ["J4"]},
        {"spread_deg": [1] * 5},
        {"spread_deg": [0.3] * 5},
        {"state": [0, 0, 0, 5, 0, 0]},
        {"window_state": []},
        {"image_file": "../other.png"},
        {"T_base_tool": np.zeros((4, 4)).tolist()},
    ):
        write_rows(manifest, [{**saved, **bad}])
        with pytest.raises(ValueError, match="第 1 行"):
            wrist_pairs.read_pairs(tmp_path)
    write_rows(manifest, [saved])
    png.write_bytes(b"bad")
    with pytest.raises(ValueError, match="内容"):
        wrist_pairs.read_pairs(tmp_path)
