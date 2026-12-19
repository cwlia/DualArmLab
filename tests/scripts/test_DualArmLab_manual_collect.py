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


def test_train_export_and_replay(
    recording: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    so101.main(["record", "export", *common, "--chunk-size", "3"])
    assert interface.dataset_info(batch / "dataset_raw")["total_frames"] == 12
    actions = rollout.load_episode(batch / "dataset_act", 0)
    assert len(actions) == 9
    assert list(actions[0].values()) == [2, 0, 0, 0, 0, 0]
    assert list(actions[-1].values()) == [18, 0, 0, 0, 0, 0]
    assert (batch / "act_qc/frames.csv").is_file()
    assert json.loads((batch / "sessions/T01/qc.json").read_text())["status"] == "合格"
