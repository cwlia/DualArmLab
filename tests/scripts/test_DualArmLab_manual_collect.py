# 用途  离线验证双摄与日志同次配对、标注、数据集导出和 ACT 回读。
# 环境  在仓库根目录执行 conda activate dualarmlab，需 pytest 及 dataset 依赖。
# 入口  由 pytest 运行，不打开串口或相机。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_manual_collect.py
# 说明  只向临时目录写入合成视频、运动日志和数据集，不上传。
"""Offline checks for so101.py record and the standalone manual collector."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import manual_collect as collect, so101

pytestmark = pytest.mark.dataset


def write_log(path: Path, video_id: str | None, *, source: str = "teleop", count: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    start = {"event": "start", "source": source}
    if video_id:
        start["video_id"] = video_id
    with path.open("w", encoding="utf-8") as out:
        print(json.dumps(start), file=out)
        for i in range(count):
            rec = {
                "event": "frame",
                "seq": i + 1,
                "t_obs_ns": collect.NS + round(i * collect.NS / 60),
                "write_ok": True,
                "state": [i, 0, 0, 0, 0, 31],
                "action": [i, 0, 0, 0, 0, 0],
                "action_sent": [i, 0, 0, 0, 0, 31],
            }
            print(json.dumps(rec), file=out)
        print(json.dumps({"event": "stop", "reason": "KeyboardInterrupt", "dropped": 0}), file=out)


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    video = tmp_path / "dualarmlab-videos/2026-12-19_10-00-00_000000"
    video.mkdir(parents=True)
    with (video / "时间戳.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["机位", "帧序号", "收到画面_相对秒", "主机可用时间_ns"])
        for name in ("主摄", "腕摄"):
            for i in range(12):
                writer.writerow([name, i, i / 30, collect.NS + round(i * collect.NS / 30)])
    log = tmp_path / "dualarmlab-logs/teleop/teleop_today.jsonl"
    write_log(log, video.name)
    return video, log


def test_exact_pair_after_reboot_and_ambiguous_id(recording: tuple[Path, Path]) -> None:
    video, log = recording
    old = log.with_name("teleop_yesterday.jsonl")
    # 跨日重启后单调时钟重叠，旧日志有更多落在窗口内的控制帧。
    write_log(old, "2026-12-18_10-00-00_000000", count=30)
    assert collect.find_motion_log(video) == log
    with pytest.raises(ValueError, match="video_id"):
        collect.compute_episode(video, old)
    write_log(old, video.name)
    with pytest.raises(ValueError, match="2 份日志"):
        collect.find_motion_log(video)


def test_legacy_explicit_and_wrong_source(recording: tuple[Path, Path]) -> None:
    video, log = recording
    write_log(log, None)
    with pytest.raises(ValueError, match="--motion-log"):
        collect.find_motion_log(video)
    assert len(collect.compute_episode(video, log)["rows"]) == 12
    write_log(log, video.name, source="replay")
    with pytest.raises(ValueError, match="teleop"):
        collect.compute_episode(video, log)


def test_collect_records_only_returned_folder(
    recording: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video, log = recording
    for view in ("top", "wrist"):
        (video / f"{view}.mp4").touch()
    video.with_name("2026-12-19_11-00-00_000000").mkdir()
    monkeypatch.setattr(collect, "run_video_teleop", lambda: video)
    out = tmp_path / "trial root"
    so101.main(
        [
            "record",
            "collect",
            "--batch-id",
            "demo01",
            "--trial-id",
            "PIL01",
            "--output-root",
            str(out),
            "--cube",
            "P1",
            "--box",
            "B1",
        ]
    )
    data = json.loads((out / "demo01/sessions/PIL01.json").read_text())
    assert data["motion_log"] == str(log)
    assert data["video_id"] == video.name
    monkeypatch.setattr(collect, "run_video_teleop", lambda: pytest.fail("Unexpected device access"))
    with pytest.raises(SystemExit, match="已存在"):
        so101.main(
            [
                "record",
                "collect",
                "--batch-id",
                "demo01",
                "--trial-id",
                "PIL01",
                "--output-root",
                str(out),
                "--cube",
                "P1",
                "--box",
                "B1",
            ]
        )


def test_no_recording_on_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    video = Mock(return_value=None)
    monkeypatch.setattr(so101, "main", video)
    with pytest.raises(RuntimeError, match="不写入"):
        collect.run_video_teleop()
    video.assert_called_once_with(["video", "--teleop"])


@pytest.mark.parametrize("bad", ["bad", "/bad", "id/", "id/name/extra", "my id/test", "../test"])
def test_dataset_id_error_before_collect(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect, "run_video_teleop", lambda: pytest.fail("Unexpected device access"))
    with pytest.raises(SystemExit, match="dataset_id"):
        so101.main(["record", "collect", "--cube", "P1", "--box", "B1", "--dataset-id", bad])


def test_alignment_starts_on_first_usable_control(recording: tuple[Path, Path]) -> None:
    video, log = recording
    views = collect.load_timestamps(video)
    views["wrist"][0] += 1
    motion = collect.load_motion_log(log)
    rows = collect.align_session(views, motion)
    assert rows[0].t_window_ns == rows[0].t_obs_ns == motion["frames"][1]["t_obs_ns"]
    assert rows[0].top_frame == rows[0].wrist_frame == 0
    views["top"] = [1, 2]
    with pytest.raises(ValueError, match="重叠"):
        collect.align_session(views, motion)


@pytest.mark.parametrize("pick_only", [False, True])
def test_train_export_and_replay(
    recording: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pick_only: bool
) -> None:
    av = pytest.importorskip("av")
    pytest.importorskip("datasets")
    from scripts.DualArmLab import interface, rollout

    video, log = recording
    for view, level in [("top", 40), ("wrist", 160)]:
        with av.open(str(video / f"{view}.mp4"), "w") as output:
            stream = output.add_stream("libx264", rate=30)
            stream.width, stream.height = 640, 480
            stream.pix_fmt = "yuv420p"
            for i in range(12):
                frame = np.full(interface.IMAGE_SHAPE, level + i, dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    out = tmp_path / "out"
    common = ["--batch-id", "BTEST", "--output-root", str(out)]
    so101.main(
        [
            "record",
            "ingest",
            *common,
            "--video-dir",
            str(video),
            "--split",
            "train",
            "--trial-id",
            "T01",
            "--cube",
            "P1",
            "--box",
            "B1",
        ]
    )
    batch = out / "BTEST"
    session = json.loads((batch / "sessions/T01.json").read_text())
    assert session["motion_log"] == str(log)
    assert session["status"] == "待标注"
    with pytest.raises(SystemExit, match="没有状态"):
        so101.main(["record", "export", *common])
    collect.main(
        [
            "annotate",
            *common,
            "--trial-id",
            "T01",
            "--frames",
            "1,2,3,5,7,9",
            "--mark",
            "合格",
        ]
    )
    original = log.read_bytes()
    log.write_bytes(original.replace(b'"action": [0,', b'"action": [1,', 1))
    with pytest.raises(SystemExit, match="已变化"):
        so101.main(["record", "export", *common, "--chunk-size", "3"])
    assert not (batch / "dataset_raw").exists()
    log.write_bytes(original)
    if pick_only:
        with pytest.raises(SystemExit, match="缺少 H"):
            so101.main(["record", "export", *common, "--pick-only"])
        annotate = ["record", "annotate", *common, "--trial-id", "T01"]
        with pytest.raises(SystemExit, match="L < H < B"):
            so101.main([*annotate, "--h-frame", "5"])
        so101.main([*annotate, "--h-frame", "4"])
        so101.main([*annotate, "--mark", "合格"])
    so101.main(["record", "export", *common, "--chunk-size", "3", *(["--pick-only"] if pick_only else [])])
    assert interface.dataset_info(batch / "dataset_raw")["total_frames"] == 12
    variant = "pick" if pick_only else "act"
    actions = rollout.load_episode(batch / f"dataset_{variant}", 0)
    assert len(actions) == (4 if pick_only else 9)
    assert list(actions[0].values()) == [2, 0, 0, 0, 0, 0]
    assert list(actions[-1].values()) == [8 if pick_only else 18, 0, 0, 0, 0, 0]
    assert (batch / f"{variant}_qc/frames.csv").is_file()
    meta = json.loads((batch / "manifest.json").read_text())
    assert meta["episodes"][0]["E"] == 9
    if pick_only:
        from scripts.DualArmLab.pick.evaluate import compare

        assert meta["clip_end"] == "H"
        assert meta["derived_task"] == interface.PICK_TASK
        assert meta["episodes"][0]["H"] == 4
        control = [json.loads(line) for line in (batch / "control.jsonl").read_text().splitlines()]
        assert [row["frame_index"] for row in control if row["in_clip"]] == [1, 2, 3, 4]
        assert not (batch / "dataset_act").exists()

        def from_state(frame: dict[str, np.ndarray]) -> np.ndarray:
            assert all(
                frame[k].shape == interface.IMAGE_SHAPE and frame[k].dtype == np.uint8
                for k in interface.IMAGE_KEYS
            )
            assert frame[interface.IMAGE_KEYS[1]].mean() > frame[interface.IMAGE_KEYS[0]].mean() + 80
            return frame["observation.state"]

        engine = Mock()
        engine.get_action.side_effect = from_state
        report = compare(engine, batch / "dataset_pick", 0, None)
        assert report["frames"] == 4 and report["invalid"] == 0
        assert report["mae"] == [0.0] * 5 + [31.0]
        assert engine.reset.call_count == 2
        with pytest.raises(ValueError, match="抓取专项"):
            compare(engine, batch / "dataset_raw", 0, None)
    assert json.loads((batch / "sessions/T01/qc.json").read_text())["status"] == "合格"


def test_pick_validation_uses_frame_weights_and_independent_resets(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("datasets")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from scripts.DualArmLab import interface
    from scripts.DualArmLab.pick.evaluate import compare_all

    root = tmp_path / "two_episodes"
    ds = LeRobotDataset.create(
        repo_id="local/two_episodes",
        root=root,
        robot_type=interface.ROBOT_TYPE,
        fps=interface.FPS,
        features=collect._dataset_features(),
        video_backend="pyav",
    )
    for episode, size in enumerate((3, 5)):
        for i in range(size):
            ds.add_frame(
                {
                    interface.IMAGE_KEYS[0]: np.full(interface.IMAGE_SHAPE, 20 + episode * 100 + i, np.uint8),
                    interface.IMAGE_KEYS[1]: np.full(
                        interface.IMAGE_SHAPE, 200 - episode * 100 - i, np.uint8
                    ),
                    "observation.state": np.array([episode, 0, 0, 0, 0, 0], np.float32),
                    "action": np.array([episode, 0, 0, 0, 0, 8 * episode], np.float32),
                    "task": interface.PICK_TASK,
                }
            )
        ds.save_episode(parallel_encoding=False)
    ds.finalize()
    observed = []

    def from_state(frame: dict[str, np.ndarray]) -> np.ndarray:
        observed.append(int(frame["observation.state"][0]))
        assert (frame[interface.IMAGE_KEYS[0]].mean() > 60) == bool(observed[-1])
        return frame["observation.state"]

    engine = Mock()
    engine.get_action.side_effect = from_state
    report = compare_all(engine, root, None)
    assert report["frames"] == 8 and report["invalid"] == 0
    assert [e["frames"] for e in report["episodes"]] == [3, 5]
    assert observed == [0] * 3 + [1] * 5
    assert report["mae"] == [0.0] * 5 + [5.0]
    assert engine.reset.call_count == 4


def test_pick_rejects_mixed_setups_and_identical_video_pairs(tmp_path: Path) -> None:
    session = {
        "trial_id": "T01",
        "split": "train",
        "status": "合格",
        "config_id": "C01",
        "calibration_id": "A",
        "source_sha256": {"top.mp4": "a", "wrist.mp4": "b"},
    }
    with pytest.raises(ValueError, match="配置号"):
        collect._check_pick_sources(tmp_path, [session, dict(session, config_id="C02")])
    with pytest.raises(ValueError, match="同一对双摄"):
        collect._check_pick_sources(tmp_path, [session, dict(session, trial_id="T02")])
    comparison = tmp_path / "validation/sessions/V01.json"
    comparison.parent.mkdir(parents=True)
    comparison.write_text(json.dumps(dict(session, split="val", trial_id="V01")))
    with pytest.raises(ValueError, match="训练和验证"):
        collect._check_pick_sources(tmp_path, [session])
    comparison.write_text(json.dumps(dict(session, split="val", trial_id="V01", status="留档")))
    collect._check_pick_sources(tmp_path, [session])


def test_optional_hold_frame() -> None:
    assert collect.parse_stage_text("1,2,3,4,5,6,7") == dict(zip("SGLHBRE", range(1, 8), strict=True))
    assert "H" not in collect.parse_stage_text("1,2,3,5,6,7")
    with pytest.raises(ValueError, match="L < H < B"):
        collect.parse_stage_text("1,2,3,2,5,6,7")


@pytest.mark.parametrize("legacy", [False, True])
def test_camera_qc_excludes_preview_and_postroll(recording, legacy):
    video, log = recording
    data = collect.compute_episode(video, log, legacy=legacy)
    times = data["views"]["wrist"]
    times[:] = [times[0] - 300_000_000, *times, times[-1] + 400_000_000]
    data["rows"] = collect.align_session(data["views"], data["motion"], legacy=legacy)
    qc = collect.qc_episode(**data)
    assert not qc["hard_errors"]
    assert not any(w["code"] == "frame_gap" for w in qc["warnings"])
    full = qc["stats"]["recording_views"]["wrist"]
    assert full["fps"] < collect.MIN_FPS and full["gap_gt_50ms"] == 2
    assert qc["stats"]["views"]["wrist"]["fps"] == 30.0
    assert qc["stats"]["views"]["wrist"]["frames"] == 12


@pytest.mark.parametrize("problem", ["slow", "truncated", "late"])
def test_camera_qc_still_rejects_bad_following(recording, problem):
    video, log = recording
    data = collect.compute_episode(video, log)
    times = data["views"]["wrist"]
    if problem == "slow":
        times.pop(4)
        times[:0] = [collect.NS - k * 16_000_000 for k in range(12, 0, -1)]
    elif problem == "truncated":
        del times[-4:]
    else:
        del times[:4]
    data["rows"] = collect.align_session(data["views"], data["motion"])
    qc = collect.qc_episode(**data)
    assert qc["stats"]["recording_views"]["wrist"]["fps"] >= collect.MIN_FPS
    if problem == "slow":
        assert "fps_low" in {err["code"] for err in qc["hard_errors"]}
        assert "frame_gap" in {err["code"] for err in qc["warnings"]}
    else:
        assert "view_coverage" in {err["code"] for err in qc["hard_errors"]}


def test_short_clip_uses_fresh_causal_first_frame(recording):
    video, log = recording
    data = collect.compute_episode(video, log)
    data["motion"]["frames"] = data["motion"]["frames"][1:4]
    data["rows"] = collect.align_session(data["views"], data["motion"])
    assert len(data["rows"]) == 2
    assert not collect.qc_episode(**data)["hard_errors"]


def test_log_binds_follower_ranges_before_first_frame(recording):
    _, log = recording
    assert collect.load_motion_log(log)["follower_ranges"] is None
    rows = log.read_text().splitlines()
    bounds = [[605, 3173], [1516, 3905], [747, 2954], [1374, 3736], [0, 4095]]
    event = json.dumps({"event": "alignment", "follower_ranges": bounds})
    rows.insert(1, event)
    log.write_text("\n".join(rows))
    assert collect.load_motion_log(log)["follower_ranges"] == bounds
    rows.insert(2, event)
    log.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="标定范围"):
        collect.load_motion_log(log)


@pytest.mark.parametrize("bad", [None, [[0, 4095]] * 4, [[0, 4096]] * 5, [[0, 0]] * 5, [[True, 4095]] * 5])
def test_invalid_follower_ranges_are_not_used(recording, bad):
    _, log = recording
    rows = log.read_text().splitlines()
    rows.insert(1, json.dumps({"event": "alignment", "follower_ranges": bad}))
    log.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="标定范围"):
        collect.load_motion_log(log)
