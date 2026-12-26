"""离线检查同步、S–H 候选筛选及原始动作保留。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab import grasp_clip as clip, manual_collect as m

pytestmark = pytest.mark.dataset


def test_causal_alignment_uses_whole_cycle_and_reduces_repeats():
    def ns(ms):
        return m.NS + ms * 1_000_000

    views = {"top": list(map(ns, [0, 36, 70, 105])), "wrist": list(map(ns, [0, 32, 65, 100]))}
    frames = [
        dict(t_obs_ns=ns(t), state=[i] * 6, action=[i + 1] * 6, action_sent=[i + 2] * 6, write_ok=True)
        for i, t in enumerate([0, 17, 34, 51, 68, 85, 102, 119])
    ]
    motion = {"frames": frames}
    baseline = m.align_session(views, motion, legacy=True)
    assert baseline[1].top_repeat
    rows = m.align_session(views, motion)
    assert len(rows) == len(baseline) == 4
    for k, row in enumerate(rows):
        assert row.top_frame == row.wrist_frame == k
        assert not row.top_repeat and not row.wrist_repeat
        assert row.top_time_ns <= row.t_obs_ns and row.wrist_time_ns <= row.t_obs_ns
        assert row.t_window_ns <= row.t_obs_ns < m.NS + round((k + 1) * m.NS / 30)
        frame = frames[row.control_index]
        assert row.t_obs_ns == frame["t_obs_ns"]
        assert (row.state, row.action, row.action_sent) == (frame["state"], frame["action"], frame["action_sent"])


def test_missing_camera_or_control_cannot_be_invented():
    views = {name: [m.NS, m.NS + 134_000_000] for name in m.VIEWS}
    frames = [{"t_obs_ns": m.NS + k * 1_000_000} for k in (0, 35, 110, 133)]
    rows = m.align_session(views, {"frames": frames})
    assert rows[1].top_repeat and rows[1].wrist_repeat
    assert rows[2].control_gap and rows[2].control_index is None
    assert rows[3].top_frame == rows[3].wrist_frame == 0


@pytest.fixture
def approach():
    rows = [
        SimpleNamespace(state=[0] * 5 + [23 if k < 8 else 11], t_obs_ns=round(k * m.NS / m.FPS), wrist_frame=k)
        for k in range(30)
    ]
    xyz = np.zeros((30, 3))
    xyz[:9, 2] = np.linspace(50, 0, 9)
    xyz[12:, 2] = 45
    return rows, xyz


def test_wrist_requires_cube_to_follow_fingers(approach):
    pytest.importorskip("cv2")
    rows, _ = approach
    frame = np.full((480, 640, 3), 200, np.uint8)
    frame[90:270, 230:410] = 10
    reader = SimpleNamespace(get=lambda k: frame)
    clip.check_wrist(reader, rows, 8, 21)
    reader.get = lambda k: frame if k < 18 else np.roll(frame, 100, axis=0)
    with pytest.raises(ValueError, match="不稳定"):
        clip.check_wrist(reader, rows, 8, 21)
    with pytest.raises(ValueError, match="未见"):
        clip.black_cube(np.full_like(frame, 255))


def test_report_and_import_share_sync_and_tail(tmp_path, capsys):
    import json

    from scripts.DualArmLab import video_stats

    header = "机位,帧序号,收到画面_相对秒,主机可用时间_ns\n"
    stamps = [f"{cam},{k},{k / 30},{m.NS + round(k * m.NS / 30)}\n" for cam in ("主摄", "腕摄") for k in range(4)]
    (tmp_path / "时间戳.csv").write_text(header + "".join(stamps), encoding="utf-8")
    status = {f"J{n}": 0 for n in range(1, 7)}
    events = [{"event": "start", "source": "teleop", "video_id": tmp_path.name}]
    for k in range(8):
        events.append(dict(
            event="frame", seq=k + 1, status=status, t_obs_ns=m.NS + round(k * m.NS / 60),
            write_ok=True, state=[0] * 6, action=[0] * 6,
        ))
    events.append(dict(event="frame", seq=9, status=status, write_ok=False))
    events.append(dict(event="stop", frames=9, reason="KeyboardInterrupt", dropped=0, torque_release_verified=True))
    log = tmp_path / "sample.jsonl"
    log.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    video_stats.report(tmp_path, log)
    report = capsys.readouterr().out
    assert "[ignored_tail]" in report and "写入未成功 0 周期" in report
    assert "主摄  配对 4/4  重复 0" in report and "腕摄  配对 4/4  重复 0" in report


def trajectory():
    """两次原始请求之间采一次反馈。第 111 个周期发起搬运，反馈滞后 4 个周期。"""
    frames = []
    for k in range(216):
        t = m.NS + round(k * m.NS / 60)
        x = min(60, max(0, k - 113) * 2)
        z = float(np.interp(k, [0, 20, 40, 60, 80, 146, 162, 176, 190], [83, 83, 0, 0, 82, 82, 5, 5, 90]))
        state = [x, 0, z, 0, 0, 20 if k < 50 or k >= 173 else 10]
        action = [min(60, max(0, k - 109) * 2), 0, z, 0, 0, 20 if k < 45 or k >= 169 else 2]
        frames.append(dict(
            event="frame", seq=k + 1, t_obs_ns=t, t_write_ns=t + 1, state=state, action=action,
            action_sent=state, j6_state="夹持保持" if 50 <= k < 169 else "自由跟随",
            write_ok=True, status={f"J{i}": 0 for i in range(1, 7)},
        ))
    return frames


@pytest.fixture
def signals(monkeypatch):
    # 前三列替代运动学，独立验证原始控制周期到对齐帧的映射。
    monkeypatch.setattr(clip, "tool_xyz_mm", lambda seq, **kwargs: np.array([row[:3] for row in seq]))
    frames = trajectory()
    views = {cam: [f["t_obs_ns"] for f in frames[::2]] for cam in m.VIEWS}
    return dict(rows=m.align_session(views, dict(frames=frames)), motion=dict(frames=frames))


def test_pick_uses_first_request_before_feedback(signals):
    evidence, reasons = {}, []
    stages = clip.propose(signals, evidence, reasons)
    assert not reasons
    assert stages == {"S": 10, "G": 23, "L": 31, "H": 54, "B": 73, "R": 85, "E": 95}
    assert evidence["close_seq"] == 46 and evidence["contact_frame"] == 25
    assert evidence["transport_seq"] == 111
    assert signals["rows"][54].control_index < 110 <= signals["rows"][55].control_index
    assert signals["rows"][55].state[0] == 0
    assert signals["rows"][55].action[0] > 0


def test_transport_request_between_aligned_frames(signals):
    frames = signals["motion"]["frames"]
    for i in range(109, 141):
        frames[i]["action"][0] = (i - 108) * 2
    evidence = {}
    assert clip.propose(signals, evidence, [])["H"] == 54
    assert evidence["transport_seq"] == 110


@pytest.mark.parametrize("problem", ["ascending", "short", "opening", "interrupted", "no_move", "no_lift"])
def test_no_pick_if_hold_uncertain(signals, problem):
    rows = signals["rows"]
    frames = signals["motion"]["frames"]
    if problem == "ascending":
        for k in range(42, 55):
            rows[k].state[2] += k - 42
    elif problem == "short":
        for k in range(41, 50):
            rows[k].state[2] = 60
    elif problem == "opening":
        rows[51].state[5] = 12
    elif problem == "interrupted":
        frames[91]["j6_state"] = "自由跟随"
    elif problem == "no_move":
        for frame in frames:
            frame["action"][0] = 0
    else:
        for row in rows:
            row.state[2] = 0
    with pytest.raises(ValueError):
        clip.propose(signals, {}, [])


@pytest.mark.parametrize("col,value", [(0, 35.01), (2, 27.99), (2, 118.01), (5, 14.99), (5, 40.01)])
def test_s_must_match_open_hover(signals, col, value):
    for row in signals["rows"][:11]:
        row.state[col] = value
    reasons = []
    assert not clip.propose(signals, {}, reasons)
    assert "S " in reasons[0]


def test_request_noise_is_not_a_grasp():
    assert clip.jaw_events(np.array([20, 20, 3, 20, 20, 19, 17, 10, 8, 8]), -1) == [5]


def test_review_uses_exact_frame_even_after_rewind(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "wrist.mp4"
    with av.open(str(path), "w") as stream:
        encoder = stream.add_stream("libx264", rate=30)
        encoder.width, encoder.height, encoder.pix_fmt = 640, 480, "yuv420p"
        for i, pts in enumerate([0, 1, 5, 7, 8, 13]):
            pixels = np.full(m.IMAGE_SHAPE, [i * 40, 30, 120], dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = pts
            for packet in encoder.encode(frame):
                stream.mux(packet)
        for packet in encoder.encode():
            stream.mux(packet)
    with av.open(str(path)) as source:
        expected = [f.to_ndarray(format="rgb24")[:, :, ::-1] for f in source.decode(video=0)]
    reader = m._ReviewVideo(path)
    try:
        for index in (2, 5, 1, 1, 4, 0):
            np.testing.assert_array_equal(reader.get_bgr(index), expected[index])
    finally:
        reader.close()


@pytest.mark.parametrize("slow_tail", [False, True])
def test_auto_pick_to_review_and_standard_export(tmp_path, signals, monkeypatch, slow_tail):
    import json

    av = pytest.importorskip("av")
    pytest.importorskip("datasets")
    from scripts.DualArmLab import so101

    video = tmp_path / "source"
    video.mkdir()
    frames = signals["motion"]["frames"]
    events = [
        dict(event="start", source="teleop", video_id=video.name),
        *frames,
        dict(event="stop", reason="KeyboardInterrupt", torque_release_verified=True, frames=len(frames)),
    ]
    log = tmp_path / "teleop.jsonl"
    log.write_text("".join(json.dumps(event) + "\n" for event in events))
    stamps = ["机位,帧序号,收到画面_相对秒,主机可用时间_ns\n"]
    for view in m.VIEWS:
        with av.open(str(video / f"{view}.mp4"), "w") as stream:
            encoder = stream.add_stream("libx264", rate=30)
            encoder.width, encoder.height, encoder.pix_fmt = 640, 480, "yuv420p"
            image = np.full(m.IMAGE_SHAPE, 200, np.uint8)
            image[100:280, 230:410] = 10
            samples = [f for k, f in enumerate(frames[::2])
                       if not (slow_tail and view == "wrist" and k in range(60, 78, 3))]
            for i, f in enumerate(samples):
                stamps.append(f"{m.VIEW_LABELS[view]},{i},{i / 30},{f['t_obs_ns']}\n")
                for packet in encoder.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    stream.mux(packet)
            for packet in encoder.encode():
                stream.mux(packet)
    (video / "时间戳.csv").write_text("".join(stamps))
    common = ["--output-root", str(tmp_path), "--batch-id", "BTest"]
    trial = [*common, "--trial-id", "T01"]
    batch = tmp_path / "BTest"
    session = batch / "sessions/T01.json"
    so101.main(["record", "ingest", *trial, "--video-dir", str(video), "--motion-log", str(log),
                "--split", "train", "--cube", "P1", "--box", "B1"])
    saved = json.loads(session.read_text())
    review = saved["pick_review"]
    assert saved["status"] == ("待复核" if slow_tail else "待标注")
    assert not any(saved["stages"].values())
    if slow_tail:
        assert saved["qc"]["hard_errors"][0]["code"] == "fps_low"
        assert any("仅 S–H" in note for note in review["review_notes"])
        assert not review["reasons"]
    assert review["stages"]["H"] == 54
    folder = batch / "sessions/T01" / Path(review["folder"]).name
    assert (folder / "stage_preview.jpg").is_file()
    assert not (folder / "dataset_act").exists()
    with av.open(str(folder / "preview.mp4")) as preview:
        assert sum(1 for _ in preview.decode(video=0)) == 45
    with pytest.raises(SystemExit, match="没有状态"):
        so101.main(["record", "export", *common, "--pick-only"])
    original = log.read_bytes()
    log.write_bytes(original + b"\n")
    with pytest.raises(SystemExit, match="已变化"):
        so101.main(["record", "annotate", *trial, "--accept-pick"])
    log.write_bytes(original)
    so101.main(["record", "annotate", *trial, "--accept-pick"])
    assert json.loads(session.read_text())["status"] == "待复核"
    with pytest.raises(SystemExit, match="已有人工标注"):
        so101.main(["record", "annotate", *trial, "--accept-pick"])
    if slow_tail:
        for stages in ("10,23,31,73,85,95", "10,23,31,71,73,85,95"):
            with pytest.raises(SystemExit, match="fps_low"):
                so101.main(["record", "annotate", *trial, "--frames", stages, "--mark", "合格"])
    so101.main(["record", "annotate", *trial, "--mark", "合格"])
    if slow_tail:
        qc = json.loads(session.read_text())["qc"]
        assert qc["pick_only"] and not qc["pick"]["hard_errors"]
        with pytest.raises(SystemExit, match="pick-only"):
            so101.main(["record", "export", *common])
    so101.main(["record", "export", *common, "--pick-only", "--chunk-size", "3"])
    assert m.dataset_info(batch / "dataset_pick")["total_frames"] == 45
    scope = json.loads((batch / "manifest.json").read_text())["episodes"][0]["quality_scope"]
    assert scope == ("S-H" if slow_tail else "full")
    assert json.loads((batch / "manifest.json").read_text())["derived_task"] == m.PICK_TASK


def test_prior_low_close_disqualifies_whole_take(signals):
    for frame in signals["motion"]["frames"][38:42]:
        frame["action"][5] = 3
    evidence, reasons = {}, []
    clip.propose(signals, evidence, reasons)
    assert evidence["previous_close_frames"] == [19]
    assert any("补抓" in reason for reason in reasons)


@pytest.mark.parametrize("dropped", [{16, 29, 38}, {16, 29, 38, 60, 72, 80}])
def test_low_pick_fps_blocks_even_with_good_full_rate(signals, monkeypatch, dropped):
    frames = signals["motion"]["frames"]
    signals["motion"].update(invalid=0, dropped=0, stop_reason="KeyboardInterrupt")
    views = {v: [f["t_obs_ns"] for i, f in enumerate(frames[::2])
                 if v != "wrist" or i not in dropped] for v in m.VIEWS}
    signals.update(views=views, rows=m.align_session(views, signals["motion"]))
    monkeypatch.setattr(clip, "validate_record", lambda *args: None)
    report = clip.analyze(Path("source"), signals)
    assert bool(report["full_session"]["hard_errors"]) == (len(dropped) > 3)
    assert report["quality"]["hard_errors"][0]["code"] == "fps_low"
    assert "S–H" in report["reasons"][0]
    assert "stages" not in report


def test_non_fps_errors_still_block_pick():
    qc = {"hard_errors": [{"code": "fps_low"}, {"code": "release_failed"}]}
    m._check_pick_quality(qc, {}, {})
    assert m._pick_errors(qc) == qc["hard_errors"]


def test_nonstandard_pause_and_late_hold_are_diagnostic_only(signals, monkeypatch):
    for row in signals["rows"][:11]:
        row.state[5] = 51
        row.state[2] = 28
    for k in range(42, 55):
        signals["rows"][k].state[2] += k - 42
    evidence, reasons = {}, []
    with pytest.raises(ValueError, match="H "):
        clip.propose(signals, evidence, reasons)
    assert evidence["approach_pause"] == {"frame": 10, "gap_mm": 20, "offset_mm": 0, "opening_pct": 51}
    assert "S" not in evidence and "H" not in evidence
    assert evidence["last_before_transport"] == 54
    assert evidence["before_transport"]["spread_mm"][2] > 3


@pytest.mark.parametrize("source", ["state", "action"])
def test_fk_uses_real_span_only_after_count_cross_check(monkeypatch, source):
    from scripts.DualArmLab import pose

    class Model:
        model_sha256 = "model"

        def compute(self, state):
            transform = np.eye(4)
            transform[0, 3] = state[3] / 1000
            return {"outside_model": ["J4"], "T_base_tool": transform}

    monkeypatch.setattr(pose, "FollowerFK", Model)
    counts = {f"J{j}": 2000 for j in range(1, 6)}
    counts["J4"] = 3115
    q = [0, 0, 0, 1115 * 360 / 4095, 0, 10]
    frame = {"seq": 1, "state": q, "follower_raw": counts.copy(), "target_raw": counts.copy()}
    bounds = [[800, 3200] for _ in range(5)]
    motion = {"frames": [frame], "follower_ranges": bounds}
    evidence = {}

    def calculate():
        return clip.tool_xyz_mm([q], motion=motion, evidence=evidence, source=source)

    assert np.isnan(clip.tool_xyz_mm([q])).all()
    assert calculate()[0, 0] == pytest.approx(q[3])
    assert evidence["outside_urdf"][source]["J4"]["count"] == 1
    assert evidence["range_source"] == "采集快照"
    motion["follower_ranges"] = None
    monkeypatch.setattr(clip, "_local_ranges", lambda: bounds)
    assert calculate()[0, 0] == pytest.approx(q[3])
    assert "本机" in evidence["range_source"]
    if source == "action":
        frame["target_raw"]["J4"] -= 10
        with pytest.raises(ValueError, match="原始目标"):
            calculate()
        frame["target_raw"]["J4"] = 3115
    frame["follower_raw"]["J4"] = 3100
    with pytest.raises(ValueError, match="换算不一致"):
        calculate()
    frame["follower_raw"]["J4"] = 3201
    with pytest.raises(ValueError, match="原始反馈"):
        calculate()


@pytest.mark.parametrize("fps_only", [False, True])
def test_pilot_video_is_never_an_acceptable_label(tmp_path, signals, monkeypatch, fps_only):
    import json

    if not fps_only:
        for row in signals["rows"][:11]:
            row.state[5] = 51
    errors = [{"code": "fps_low", "detail": "腕摄帧率不足"}] if fps_only else []
    video, log = tmp_path / "video", tmp_path / "log"
    monkeypatch.setattr(m, "_source_hashes", lambda *args: {})
    monkeypatch.setattr(m, "compute_episode", lambda *args, **kwargs: signals)
    monkeypatch.setattr(m, "qc_episode", lambda **kwargs: {"hard_errors": errors.copy()})
    monkeypatch.setattr(clip, "validate_record", lambda *args: None)
    monkeypatch.setattr(m, "pick_clip_qc", lambda *args: {"hard_errors": errors.copy()})
    monkeypatch.setattr(m, "VideoFrames", lambda *args: SimpleNamespace(close=lambda: None, get=lambda i: i))
    monkeypatch.setattr(clip, "black_cube", lambda *args: None)
    monkeypatch.setattr(clip, "check_wrist", lambda *args: None)
    written = []
    monkeypatch.setattr(clip, "write_clip", lambda *a, diagnostic=False: written.append(diagnostic))
    for split in ("pilot", "train", "val"):
        meta = dict(split=split, source_sha256={}, total_frames=len(signals["rows"]))
        report = clip.extract(video, log, tmp_path / split, session=meta)
        assert report.get("stages") is None
        assert ("diagnostic" in report) == (split == "pilot")
        assert json.loads((tmp_path / split / "report.json").read_text())["status"] == "未生成候选"
        if fps_only:
            assert (report["evidence"]["S"], report["evidence"]["H"]) == (10, 54)
            assert report["reasons"] == ["腕摄帧率不足"]
        else:
            report["full_session"]["hard_errors"] = [{"code": "fps_low"}]
        assert clip.pilot_diagnostic(video, signals, report) is not None
        report["full_session"]["hard_errors"].append({"code": "incomplete_log"})
        assert clip.pilot_diagnostic(video, signals, report) is None
    assert written == [True]


@pytest.mark.parametrize("gap,offset,opening", [(20, 35, 15), (26.54, 20, 25.3), (40, 35, 15), (110, 35, 40), (65, 8, 32.67)])
def test_review_hover_inclusive_limits(signals, gap, offset, opening):
    for row in signals["rows"][:11]:
        row.state[0], row.state[2], row.state[5] = offset, gap + 8, opening
    reasons = []
    assert clip.propose(signals, {}, reasons)["S"] == 10
    assert not reasons


@pytest.mark.parametrize("height,offset,accepted", [
    (60, 30, True), (130, 30, True), (59.99, 0, False), (130.01, 0, False), (90, 30.01, False)
])
def test_review_handoff_limits(height, offset, accepted):
    rows = [SimpleNamespace(state=[0] * 5 + [10], t_obs_ns=round(k * 1e9 / 30)) for k in range(8)]
    xyz = np.zeros((8, 3))
    xyz[1:] = [offset, 0, height - clip.PICK_MM]
    if accepted:
        clip.handoff(rows, xyz, 0, 1, 7)
        rows[-1].t_obs_ns -= 1
    with pytest.raises(ValueError, match="H "):
        clip.handoff(rows, xyz, 0, 1, 7)


@pytest.mark.parametrize("visible", [2, 4])
def test_pilot_diagnostic_requires_cube_before_close(monkeypatch, visible):
    report = {
        "evidence": {"S": 1, "G": 4, "contact_frame": 5, "L": 6, "last_before_transport": 8, "R": 10},
        "full_session": {"hard_errors": [{"code": "fps_low"}]},
        "reasons": ["H 偏移"],
    }
    data = {"rows": [SimpleNamespace(wrist_frame=i) for i in range(11)]}

    def detect(i):
        if i < visible:
            raise ValueError("目标出框")

    monkeypatch.setattr(clip, "clip_quality", lambda *args, **kwargs: {"hard_errors": []})
    monkeypatch.setattr(m, "VideoFrames", lambda *args: SimpleNamespace(close=lambda: None, get=lambda i: i))
    monkeypatch.setattr(clip, "black_cube", detect)
    monkeypatch.setattr(clip, "check_wrist", lambda *args: None)
    diagnostic = clip.pilot_diagnostic(Path("video"), data, report)
    assert "stages" not in report
    if visible < 4:
        assert diagnostic["start"] == 1
        assert "首次完整识别在第 2 窗" in report["reasons"][-1]
    else:
        assert diagnostic is None


def test_low_hover_is_not_table_contact(signals):
    for row in signals["rows"][:11]:
        row.state[2] = 19.9 + 8
    evidence, reasons = {}, []
    assert clip.propose(signals, evidence, reasons) == {}
    assert "S" not in evidence and "19.9" in reasons[0]


@pytest.fixture
def guarded_return(signals, monkeypatch):
    frames = signals["motion"]["frames"]
    views = {name: [f["t_obs_ns"] for f in frames[::2]] for name in m.VIEWS}
    last = frames[-1]
    for key in ("t_write_ns", "action", "action_sent"):
        del last[key]
    last.update(write_ok=False, requested_raw={"J2": 1515}, action_source="teleoperate", phase="following")
    signals["motion"].update(
        stop_frames=len(frames), stop_dropped=0, stop_after_frame=True,
        release_verified=True, dropped=0, invalid=0, sequence_error=False, video_id="take",
        stop_reason="ValueError J2 目标 1515，端点偏差过大或读数跳变，停止跟随",
        follower_ranges=[[0, 4095], [1516, 3905], [0, 4095], [0, 4095], [0, 4095]],
    )
    signals.update(views=views, rows=m.align_session(views, signals["motion"]))
    monkeypatch.setattr(m, "VideoFrames", lambda *a: SimpleNamespace(close=lambda: None, get=lambda i: i))
    monkeypatch.setattr(clip, "check_wrist", lambda *a: None)
    monkeypatch.setattr(clip, "black_cube", lambda *a: None)
    return signals


def test_post_withdrawal_review_keeps_full_take_rejected(guarded_return):
    report = clip.analyze(Path("take"), guarded_return)
    assert "stages" not in report and report["review_segment"]["frames"] == 45
    assert report["return_stop"]["withdraw_frame"] == 95
    assert report["return_stop"]["seq"] == 216
    assert not report["quality"]["hard_errors"]
    assert "write_failed" in {item["code"] for item in report["full_session"]["hard_errors"]}
    assert len(guarded_return["motion"]["frames"]) == 216
    assert not guarded_return["motion"]["frames"][-1]["write_ok"]


@pytest.mark.parametrize("change", [
    {"stop_dropped": 1}, {"stop_frames": 215}, {"stop_after_frame": False}, {"release_verified": False},
    {"sequence_error": True}, {"stop_reason": "其他故障"}, {"invalid": 1}, {"video_id": "other"},
])
def test_guarded_review_rejects_bad_stop(guarded_return, change):
    guarded_return["motion"].update(change)
    assert not clip.analyze(Path("take"), guarded_return).get("review_segment")


@pytest.mark.parametrize("index,change", [
    (-1, {"write_attempted": True}), (-1, {"t_write_ns": 1}), (-1, {"j6_status": 32}),
    (-1, {"requested_raw": {"J2": 1516}}), (33, {"write_ok": False}), (33, {"status": {}}),
])
def test_guarded_review_cannot_hide_anomalies(guarded_return, index, change):
    guarded_return["motion"]["frames"][index].update(change)
    assert "review_segment" not in clip.analyze(Path("take"), guarded_return)


def test_guard_before_withdrawal_rejects_even_good_grasp(guarded_return):
    d = guarded_return
    frames = d["motion"]["frames"]
    for frame in frames[176:]:
        frame["state"][2] = 5
    d["rows"] = m.align_session(d["views"], d["motion"])
    report = clip.analyze(Path("take"), d)
    assert "review_segment" not in report and "return_stop" not in report
    assert "撤离" in report["reasons"][-1]


@pytest.mark.parametrize("earlier_visible,expected", [(True, 7), (False, 15)])
def test_lower_pause_preserves_visible_high_hover(monkeypatch, earlier_visible, expected):
    rows = [SimpleNamespace(state=[0]*5 + [24], wrist_frame=i) for i in range(20)]
    xyz = np.zeros((20, 3))
    xyz[:8, 2] = 73
    xyz[8:16, 2] = 34
    monkeypatch.setattr(m, "VideoFrames", lambda *args: SimpleNamespace(close=lambda: None, get=lambda i: i))

    def detect(i):
        if i == 7 and not earlier_visible:
            raise ValueError("出框")

    monkeypatch.setattr(clip, "black_cube", detect)
    assert clip.hover(rows, xyz, 17, 19, video=Path("take")) == expected


def test_high_jaw_adjustments_preserve_first_low_request(signals):
    frames = signals["motion"]["frames"]
    # 未重新张开，先在高处两次调小开度，进入悬停后分两段夹取。
    for i in range(6):
        frames[i]["action"][5] = 30 if i < 1 else 25
    for row in signals["rows"][:4]:
        row.state[2] = 300
    for frame in frames[38:45]:
        frame["action"][5] = 16
    evidence, reasons = {}, []
    stages = clip.propose(signals, evidence, reasons)
    assert not reasons
    assert evidence["high_adjustment_frames"] == [1, 3]
    assert stages["S"] == 10 and stages["G"] == 19
    assert evidence["close_seq"] == 39


def test_only_high_adjustment_cannot_replace_grasp(signals):
    for row in signals["rows"][:4]:
        row.state[2] = 300
    for frame in signals["motion"]["frames"][2:169]:
        frame["action"][5] = 15
    with pytest.raises(ValueError, match="高位调爪"):
        clip.propose(signals, {}, [])


def test_high_adjustment_cannot_hide_earlier_low_close(signals):
    for frame in signals["motion"]["frames"][:2]:
        frame["action"][5] = 36
    for frame in signals["motion"]["frames"][2:7]:
        frame["action"][5] = 31
    signals["rows"][1].state[2] = 0
    signals["rows"][4].state[2] = 300
    evidence, reasons = {}, []
    clip.propose(signals, evidence, reasons)
    assert evidence["previous_close_frames"] == [1]
    assert any("补抓" in r for r in reasons)


def _adjust_at_hover(signals):
    frames = signals["motion"]["frames"]
    for frame in frames[:3]:
        frame["action"][5] = 28
        frame["state"][5] = 28
    for row in signals["rows"][:2]:
        row.state[5] = 28
    # 调整时短暂出现未确认负载，后续自由张爪并独立停稳。
    frames[4].update(j6_state="疑似接触", j6_contact_raw=None, j6_relief_raw=0)
    return frames


def test_open_hover_after_adjustment_separates_real_close(signals):
    frames = _adjust_at_hover(signals)
    for frame in frames[38:45]:
        frame["action"][5] = 16
    ev, reasons = {}, []
    stages = clip.propose(signals, ev, reasons)
    assert not reasons
    assert ev["high_adjustment_frames"] == [2] and ev["hover_adjustment_seq"] == 4
    assert stages["S"] == 10 and stages["G"] == 19
    assert ev["last_close_frame"] == 23 and ev["close_seq"] == 39


@pytest.mark.parametrize("fault", ["low", "contact", "blocked", "relief", "closed", "moving", "suspected"])
def test_do_not_discard_uncertain_or_low_first_close(signals, fault):
    frames = _adjust_at_hover(signals)
    if fault == "low":
        signals["rows"][2].state[2] = 22
    elif fault == "contact":
        frames[4]["j6_contact_raw"] = 2222
    elif fault == "blocked":
        frames[4]["j6_state"] = "闭合受阻"
    elif fault == "relief":
        frames[4]["j6_relief_raw"] = 2
    elif fault == "closed":
        frames[5]["state"][5] = 9
    elif fault == "moving":
        for i, row in enumerate(signals["rows"][:11]):
            row.state[2] += (10 - i) * 3
    else:
        for frame in frames[4:13]:
            frame["j6_state"] = "疑似接触"
    ev = {}
    clip.propose(signals, ev, [])
    assert "hover_adjustment_seq" not in ev and ev["G"] == 2


def test_wrist_square_rotated_with_low_axis_aligned_fill():
    cv2 = pytest.importorskip("cv2")
    image = np.full((240, 320, 3), 220, np.uint8)
    corners = cv2.boxPoints(((160, 120), (84, 84), 39)).astype(np.int32)
    cv2.fillConvexPoly(image, corners, (5, 5, 5))
    assert clip.black_cube(image, single=True)[2] > 0.08
    image[100:140, 130:190] = 220
    with pytest.raises(ValueError):
        clip.black_cube(image, single=True)


@pytest.mark.parametrize("fault", [None, "repeat", "drop", "side", "second", "jump", "small", "no_anchor"])
def test_top_edge_lift_requires_continuous_single_anchored_object(fault):
    pytest.importorskip("cv2")
    frames = np.full((20, 240, 320, 3), 220, np.uint8)
    frames[:8, 4:98, 110:210] = 0
    frames[8:, :90, 110:210] = 0
    rows = [SimpleNamespace(wrist_frame=i) for i in range(len(frames))]
    if fault == "repeat":
        for row in rows[:8]:
            row.wrist_frame = 0
    elif fault == "drop":
        frames[12] = 220
    elif fault == "side":
        frames[12, :90, :110] = 0
    elif fault == "second":
        frames[12, 130:192, 30:85] = 0
    elif fault == "jump":
        frames[12] = np.roll(frames[12], 26, axis=1)
    elif fault == "small":
        frames[12, 25:] = 220
    elif fault == "no_anchor":
        frames[:8] = frames[8]
    reader = SimpleNamespace(get=frames.__getitem__)
    if fault:
        with pytest.raises(ValueError):
            clip.check_wrist(reader, rows, 0, 19)
    else:
        assert clip.check_wrist(reader, rows, 0, 19) == dict(edge="top", first=8, last=19, windows=12)


@pytest.mark.parametrize("lost", [True, False])
def test_small_bottom_start_must_stay_visible(lost):
    pytest.importorskip("cv2")
    frames = np.full((18, 240, 320, 3), 220, np.uint8)
    frames[:6, 195:, 130:188] = 0
    frames[6:, 60:160, 110:210] = 0
    rows = [SimpleNamespace(wrist_frame=i) for i in range(len(frames))]
    reader = SimpleNamespace(get=frames.__getitem__)
    ev = dict(S=0, G=13, last_close_frame=13, contact_frame=16)
    if lost:
        frames[5] = 220
        with pytest.raises(ValueError):
            clip._check_start(reader, rows, ev)
    else:
        clip._check_start(reader, rows, ev)
        assert ev["partial_start"]["full_before_close"] == [7, 12]
