#!/usr/bin/env python3
# 用途  人工数采一站式脚本：采集前检查、单条遥操录制、阶段帧标注、时间对齐与质检，导出 LeRobotDataset v3 与 ACT 离线质检索引。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  python scripts/DualArmLab/so101.py record <子命令> [参数]，也可直接运行 manual_collect.py
# 帮助  python scripts/DualArmLab/so101.py record --help
# 示例  python scripts/DualArmLab/so101.py record check
#       python scripts/DualArmLab/so101.py record collect --split pilot --cube P1 --box B1
# 说明  录制直接调用 so101.py video --teleop（终端输入 y 才启动遥操）。离线子命令不打开串口或相机。
"""SO-101 人工数采工作流：采集 → 标注 → 对齐质检 → 导出可训练数据集。

依据 docs/DualArmLab/README.md、运行与联调.md、ACT离线质检.md、
虚实统一接口与数据采集规范-v1.0.md 及《人工数采协议 v3.0》。

子命令：
  check     查看仓库配置、依赖与设备路径（不打开设备）
  collect   引导完成单条遥操录制并保存原始对齐记录与质检
  ingest    对已有 video --teleop 目录做离线整理（不访问设备）
  grasp     自动截取黑块抓取 S–H，导出待复核片段和同步报告
  annotate  回看录像标注 S/G/L/[H]/B/R/E 阶段帧，可重复编辑
  suggest   根据运动日志推断阶段帧候选并生成复核拼图（须人工确认）
  report    查看批次内各试次的质检结果
  export    将合格试次导出为 LeRobotDataset v3（原始集 + 训练/验证裁剪集）
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import joint_ranges
    from .interface import AXES, FPS, IMAGE_SHAPE, PICK_TASK, ROBOT_TYPE, VIEWS, dataset_info
else:
    import joint_ranges
    from interface import AXES, FPS, IMAGE_SHAPE, PICK_TASK, ROBOT_TYPE, VIEWS, dataset_info

# ── 协议常量（《人工数采协议 v3.0》/ 仓库配置） ──────────────────────────────
NS = 1_000_000_000
MIN_FPS = 28.5  # 30 Hz 的 95% 复核线
MIN_CONTROL_HZ = 57.0  # 60 Hz 控制循环的 95%
MAX_SYNC_MS = 33.3  # 单帧周期，图像年龄/双摄时差复核线
GAP_REVIEW_MS = 50.0  # 录像间隔复核线
VIEW_LABELS = {"top": "主摄", "wrist": "腕摄"}
STAGE_KEYS = ("S", "G", "L", "B", "R", "E")
PICK_STAGE_KEYS = ("S", "G", "L", "H", "B", "R", "E")
SPLIT_PREFIX = {"pilot": "PIL", "train": "T", "val": "V", "control": "D", "acceptance": "A"}
FROZEN = {("P1", "B3"), ("P2", "B1"), ("P3", "B2"), ("P4", "B3"), ("P5", "B1")}
CUBE_CHOICES = ("P1", "P2", "P3", "P4", "P5")
BOX_CHOICES = ("B1", "B2", "B3")
UNITS = ["degree"] * 5 + ["percent_open"]
TASK_ID = "pick_black_cube_into_white_bin"
PROTOCOL_VERSION = "V1"

ALIGNMENT_FIELDS = (
    "frame_index",
    "t_window_ns",
    "t_obs_ns",
    "control_seq",
    "top_frame",
    "top_time_ns",
    "wrist_frame",
    "wrist_time_ns",
    "top_age_ms",
    "wrist_age_ms",
    "skew_ms",
    "top_repeat",
    "wrist_repeat",
    "write_ok",
    "control_gap",
    "missing_top",
    "missing_wrist",
)
FRAMES_FIELDS = (
    "dataset_id",
    "episode_index",
    "index",
    "frame_index",
    "source_dataset_id",
    "source_episode_index",
    "top",
    "wrist",
    "state",
    "action",
)
STAGE_CODES = {
    "stage_type",
    "stage_range",
    "stage_order",
    "stage_missing_frame",
    "stage_sync",
    "stage_sync_review",
    "short_tail",
}


# ── 基础工具 ────────────────────────────────────────────────────────────────
def _iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _resolve_out(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _repo_root() -> Path:
    env = os.environ.get("DUALARMLAB_ROOT")
    starts: list[Path] = []
    if env:
        starts.append(Path(env).expanduser())
    starts += [Path.cwd(), Path(__file__).resolve().parent]
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / "configs/DualArmLab/so101.yaml").is_file() and (
                candidate / "scripts/DualArmLab/so101.py"
            ).is_file():
                return candidate
    raise ValueError("找不到 DualArmLab 仓库根目录。请在仓库根目录运行，或设置 DUALARMLAB_ROOT。")


def _read_config(repo: Path) -> dict[str, Any]:
    """读取 so101.yaml 的任务与试录数据集标识。yaml 缺失时用最小回退解析。"""
    path = repo / "configs/DualArmLab/so101.yaml"
    text = path.read_text(encoding="utf-8")
    task = trial_repo = None
    fps = FPS
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        dataset = data.get("dataset", {}) if isinstance(data, dict) else {}
        task = dataset.get("single_task")
        trial_repo = dataset.get("repo_id")
        if isinstance(dataset.get("fps"), int):
            fps = dataset["fps"]
    except ImportError:
        m = re.search(r'single_task:\s*"(.*)"', text)
        if m:
            task = m.group(1)
        m = re.search(r"repo_id:\s*(\S+)", text)
        if m:
            trial_repo = m.group(1)
    if fps != FPS:
        raise ValueError(f"so101.yaml 的 dataset.fps={fps}，协议要求 {FPS} Hz，请先对齐配置")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("so101.yaml 缺少 dataset.single_task")
    if not isinstance(trial_repo, str) or not trial_repo.strip():
        trial_repo = "local/pick_black_cube_into_white_bin_trial"
    return {"task": task, "trial_repo_id": trial_repo, "fps": fps}


def _git_commit(repo: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _read_chunk_size(repo: Path, fallback: int = 30) -> int:
    path = repo / "configs/DualArmLab/train_act.yaml"
    if not path.is_file():
        return fallback
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        value = data.get("chunk_size") if isinstance(data, dict) else None
        return value if type(value) is int and value > 0 else fallback
    except ImportError:
        match = re.search(r"chunk_size:\s*(\d+)", text)
        return int(match.group(1)) if match else fallback


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _six(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        return None
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            return None
        out.append(float(item))
    return out


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _fmt_float(value: float | None, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


# ── 时间戳、运动日志与对齐 ──────────────────────────────────────────────────
def load_timestamps(folder: Path) -> dict[str, list[int]]:
    """读取双摄录像的 时间戳.csv，按机位返回主机单调时钟纳秒时间戳。"""
    path = folder / "时间戳.csv"
    if not path.is_file():
        raise ValueError(f"找不到 {path}，请确认是 video --teleop 生成的录像目录")
    views: dict[str, list[int]] = {"top": [], "wrist": []}
    mapping = {"主摄": "top", "top": "top", "腕摄": "wrist", "wrist": "wrist"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        required = {"机位", "帧序号", "收到画面_相对秒", "主机可用时间_ns"}
        missing = required - fields
        if missing:
            raise ValueError(f"时间戳.csv 缺少字段 {sorted(missing)}")
        for row in reader:
            label = (row.get("机位") or "").strip()
            view = mapping.get(label)
            if view is None:
                raise ValueError(f"时间戳.csv 第 {reader.line_num} 行未知机位 {label!r}")
            try:
                index = int(row["帧序号"])
                stamp = int(row["主机可用时间_ns"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"时间戳.csv 第 {reader.line_num} 行帧号或时间无效") from exc
            if index != len(views[view]):
                raise ValueError(
                    f"时间戳.csv 第 {reader.line_num} 行 {view} 帧序号应为 {len(views[view])}，收到 {index}"
                )
            if stamp <= 0:
                raise ValueError(f"时间戳.csv 第 {reader.line_num} 行主机时间无效")
            if views[view] and stamp <= views[view][-1]:
                raise ValueError(f"{VIEW_LABELS[view]}时间戳重复或倒序")
            views[view].append(stamp)
    for view in VIEWS:
        if not views[view]:
            raise ValueError(f"时间戳.csv 中没有{VIEW_LABELS[view]}帧")
    return views


def _interrupted_tail(frames: list[dict[str, Any]], stop: dict[str, Any]) -> bool:
    """仅认可确认卸力、无报警且在写入前被 Ctrl+C 截断的最后一个控制周期。"""
    if len(frames) < 2:
        return False
    last = frames[-1]
    zero_status = {f"J{n}": 0 for n in range(1, 7)}
    # Executor.cycle 在 finally 记录周期。Ctrl+C 可在首次主臂读数落入 trace 之前
    # 触发，此时只允许初始化字段和 MotionLog 写入的完整元数据，不能包含后续操作。
    metadata = {"time", "elapsed_ms", "event", "seq", "dt_ms", "write_ok", "phase", "action_source"}
    raw = last.get("leader_raw")
    metadata_only = (
        last.keys() == metadata
        and isinstance(last["time"], str)
        and bool(last["time"])
        and type(last["elapsed_ms"]) in (int, float)
        and 0 <= last["elapsed_ms"] < math.inf
        and type(last["dt_ms"]) in (int, float)
        and 0 < last["dt_ms"] < math.inf
    )
    leader_only = (
        isinstance(raw, dict)
        and raw.keys() == zero_status.keys()
        and all(type(value) is int for value in raw.values())
        and last.keys() <= metadata | {"leader_raw"}
    )
    before_follower = (
        last.get("phase") == "following"
        and last.get("action_source") == "teleoperate"
        and (metadata_only or leader_only)
    )
    return (
        stop.get("reason") == "KeyboardInterrupt"
        and stop.get("torque_release_verified") is True
        and stop.get("dropped") == 0
        and stop.get("frames") == len(frames)
        and last.get("write_ok") is False
        and last.get("write_attempted", False) is False
        and not {"t_write_ns", "write_ms", "action_sent"}.intersection(last)
        and all(
            frame.get("seq") == seq
            and (frame.get("status") == zero_status or (frame is last and before_follower))
            and frame.get("j6_status", 0) == 0
            for seq, frame in enumerate(frames, 1)
        )
        and all(frame.get("write_ok") is True and type(frame.get("t_obs_ns")) is int for frame in frames[:-1])
        and (
            "t_obs_ns" not in last
            or (type(last["t_obs_ns"]) is int and last["t_obs_ns"] > frames[-2]["t_obs_ns"])
        )
    )


def load_motion_log(path: Path, *, video_id: str | None = None) -> dict[str, Any]:
    """读取 teleop 运动 JSONL，保留 frame 记录与写日志诊断。"""
    if not path.is_file():
        raise ValueError(f"找不到运动日志 {path}")
    frames: list[dict[str, Any]] = []
    stop: dict[str, Any] | None = None
    previous_event = None
    stop_after_frame = False
    ignored_tail_seq = None
    follower_ranges = None
    header: dict[str, Any] | None = None
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"运动日志第 {line_no} 行不是有效 JSON：{exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"运动日志第 {line_no} 行应为 JSON 对象")
            if stop is not None:
                raise ValueError("运动日志 stop 后仍有记录，请检查是否拼接了多次试次")
            event = row.get("event")
            if event == "start":
                if header is not None or frames or row.get("source") != "teleop":
                    raise ValueError("请指定单次 teleop 运动日志，不能使用回放或策略日志")
                header = row
                if video_id and row.get("video_id") and row["video_id"] != video_id:
                    raise ValueError("运动日志的 video_id 与录像目录不一致，请核对同次原片")
            elif event == "alignment" and "follower_ranges" in row:
                bounds = row["follower_ranges"]
                if header is None or frames or follower_ranges is not None:
                    raise ValueError("从臂标定范围只能在日志启动后、首帧之前记录一次")
                joint_ranges.validate_snapshot(bounds)
                follower_ranges = bounds
            elif event == "stop":
                stop = row
                stop_after_frame = previous_event == "frame"
                if stop_after_frame and _interrupted_tail(frames, stop):
                    ignored_tail_seq = frames.pop()["seq"]
            elif event == "frame":
                frames.append(row)
            previous_event = event
    if header is None:
        raise ValueError("运动日志缺少 teleop 的 start 记录，请使用原始 JSONL")
    stop = stop or {}
    sequence_error = any(frame.get("seq", seq) != seq for seq, frame in enumerate(frames, 1)) or (
        "frames" in stop and stop["frames"] != len(frames) + int(ignored_tail_seq is not None)
    )
    invalid = sum(type(frame.get("t_obs_ns")) is not int for frame in frames)
    frames = [frame for frame in frames if type(frame.get("t_obs_ns")) is int]
    if not frames:
        raise ValueError("运动日志没有含 t_obs_ns 的 frame 记录（旧版相对时间日志不能配对）")
    for prev, cur in pairwise(frames):
        if cur["t_obs_ns"] <= prev["t_obs_ns"]:
            raise ValueError("运动日志 t_obs_ns 乱序或重复")
    return {
        "frames": frames,
        "dropped": int(stop.get("dropped") or 0),
        "stop_reason": stop.get("reason"),
        "stop_after_frame": stop_after_frame,
        "stop_frames": stop.get("frames"),
        "stop_dropped": stop.get("dropped"),
        "release_verified": stop.get("torque_release_verified"),
        "sequence_error": sequence_error,
        "ignored_tail_seq": ignored_tail_seq,
        "video_id": header.get("video_id"),
        "follower_ranges": follower_ranges,
        "invalid": invalid,
        "path": str(path),
    }


def find_motion_log(video_dir: Path) -> Path:
    """只按本轮录像编号自动配对。单调时钟只用于同一次采集内的帧对齐。"""
    log_dir = Path.home() / "dualarmlab-logs" / "teleop"
    matches = []
    for path in log_dir.glob("*.jsonl"):
        try:
            with path.open(encoding="utf-8") as stream:
                header = json.loads(stream.readline())
        except (OSError, ValueError):
            continue
        if (
            isinstance(header, dict)
            and header.get("event") == "start"
            and header.get("source") == "teleop"
            and header.get("video_id") == video_dir.name
        ):
            matches.append(path)
    if len(matches) != 1:
        raise ValueError(
            f"录像 {video_dir.name} 对应 {len(matches)} 份日志。"
            "请核对原片与同次遥操 JSONL 后使用 ingest --motion-log 明确指定。"
        )
    return matches[0]


@dataclass
class AlignedRow:
    frame_index: int
    t_window_ns: int
    t_obs_ns: int | None
    control_index: int | None
    state: list[float] | None
    action: list[float] | None
    action_sent: list[float] | None
    write_ok: bool
    control_gap: bool
    top_frame: int | None
    top_time_ns: int | None
    wrist_frame: int | None
    wrist_time_ns: int | None
    top_age_ms: float | None
    wrist_age_ms: float | None
    skew_ms: float | None
    top_repeat: bool
    wrist_repeat: bool


def _sync_indices(
    times: list[int], views: dict[str, list[int]], start: int, fps: int
) -> list[int | None]:
    """每窗一个真实控制周期。全局比较路径，避免贪心用掉下一窗唯一能用的画面。"""
    top, wrist = views["top"], views["wrist"]
    period = NS / fps
    # 代价按字典序排列。超过同步线的窗数、复用次数、时差和控制周期抖动。
    costs = {-1: (0, 0, 0)}
    previous = {-1: (-1, -1)}
    links = []
    begin = start
    while begin < len(times):
        end = bisect_left(times, times[start] + round((len(links) + 1) * NS / fps), lo=begin)
        choices = range(begin, end) if links else range(start, start + 1)
        parents = {}
        current = {}
        pairs = {}
        # 空窗保留，不能通过复制状态或压缩时间填平。
        for pos in choices or [-1]:
            if pos == -1:
                parent = min(costs, key=costs.__getitem__)
                parents[pos], current[pos], pairs[pos] = parent, costs[parent], (-1, -1)
                continue
            stamp = times[pos]
            a, b = bisect_right(top, stamp) - 1, bisect_right(wrist, stamp) - 1
            pairs[pos] = (a, b)
            age = stamp - min(top[a], wrist[b])
            skew = abs(top[a] - wrist[b])
            options = {}
            for prev, (stale, repeats, delay) in costs.items():
                pa, pb = previous[prev]
                jitter = abs(stamp - times[prev] - period) if prev >= 0 else 0
                options[prev] = (
                    stale + int(age > MAX_SYNC_MS * 1e6),
                    repeats + (a == pa) + (b == pb),
                    delay + age + skew + round(jitter),
                )
            parent = min(options, key=options.__getitem__)
            parents[pos], current[pos] = parent, options[parent]
        costs, previous = current, pairs
        links.append(parents)
        begin = end
    result = []
    pos = min(costs, key=costs.__getitem__)
    for parents in reversed(links):
        result.append(pos if pos >= 0 else None)
        pos = parents[pos]
    return result[::-1]


def align_session(
    views: dict[str, list[int]], motion: dict[str, Any], fps: int = FPS, *, legacy: bool = False
) -> list[AlignedRow]:
    """按固定时间窗选取完整周期，双摄均取不晚于该周期 t_obs 的最新帧。"""
    if not 0 < fps <= NS:
        raise ValueError("对齐频率无效")
    top, wrist = views["top"], views["wrist"]
    frames = motion["frames"]
    times = [frame["t_obs_ns"] for frame in frames]
    first = bisect_left(times, max(top[0], wrist[0]))
    if first == len(times) or times[first] > min(top[-1], wrist[-1]):
        raise ValueError("双摄录像与控制日志时段没有重叠，无法对齐")
    # 规范 §4.4 以两路画面都已可用时的首个控制周期为起点。
    selected = None if legacy else _sync_indices(times, views, first, fps)
    t0, t_end = times[first], times[-1]
    rows: list[AlignedRow] = []
    prev_top = prev_wrist = None
    index = 0
    while True:
        t_window = t0 + int(round(index * NS / fps))
        if t_window > t_end:
            break
        t_next = t0 + int(round((index + 1) * NS / fps))
        pos = bisect_left(times, t_window) if selected is None else selected[index]
        if pos is None or pos >= len(frames) or times[pos] >= t_next:
            rows.append(
                AlignedRow(
                    frame_index=index,
                    t_window_ns=t_window,
                    t_obs_ns=None,
                    control_index=None,
                    state=None,
                    action=None,
                    action_sent=None,
                    write_ok=False,
                    control_gap=True,
                    top_frame=None,
                    top_time_ns=None,
                    wrist_frame=None,
                    wrist_time_ns=None,
                    top_age_ms=None,
                    wrist_age_ms=None,
                    skew_ms=None,
                    top_repeat=False,
                    wrist_repeat=False,
                )
            )
            index += 1
            continue
        rec = frames[pos]
        t_obs = times[pos]
        top_idx = bisect_right(top, t_obs) - 1
        wrist_idx = bisect_right(wrist, t_obs) - 1
        top_frame = top_idx if top_idx >= 0 else None
        wrist_frame = wrist_idx if wrist_idx >= 0 else None
        top_age = (t_obs - top[top_idx]) / 1e6 if top_idx >= 0 else None
        wrist_age = (t_obs - wrist[wrist_idx]) / 1e6 if wrist_idx >= 0 else None
        skew = abs(top[top_idx] - wrist[wrist_idx]) / 1e6 if top_idx >= 0 and wrist_idx >= 0 else None
        top_repeat = top_frame is not None and prev_top is not None and top_frame == prev_top
        wrist_repeat = wrist_frame is not None and prev_wrist is not None and wrist_frame == prev_wrist
        if top_frame is not None:
            prev_top = top_frame
        if wrist_frame is not None:
            prev_wrist = wrist_frame
        rows.append(
            AlignedRow(
                frame_index=index,
                t_window_ns=t_window,
                t_obs_ns=t_obs,
                control_index=pos,
                state=_six(rec.get("state")),
                action=_six(rec.get("action")),
                action_sent=_six(rec.get("action_sent")),
                write_ok=rec.get("write_ok") is True,
                control_gap=False,
                top_frame=top_frame,
                top_time_ns=top[top_idx] if top_idx >= 0 else None,
                wrist_frame=wrist_frame,
                wrist_time_ns=wrist[wrist_idx] if wrist_idx >= 0 else None,
                top_age_ms=top_age,
                wrist_age_ms=wrist_age,
                skew_ms=skew,
                top_repeat=top_repeat,
                wrist_repeat=wrist_repeat,
            )
        )
        index += 1
    if len(rows) < 2:
        raise ValueError("对齐后的有效帧不足 2 帧，录像或运动日志过短")
    return rows


def compute_episode(video_dir: Path, motion_log: Path, *, legacy: bool = False) -> dict[str, Any]:
    views = load_timestamps(video_dir)
    motion = load_motion_log(motion_log, video_id=video_dir.name)
    rows = align_session(views, motion, legacy=legacy)
    return {"views": views, "motion": motion, "rows": rows}


# ── 质量检查 ────────────────────────────────────────────────────────────────
def _issue(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": detail}


def _view_stats(stamps: list[int]) -> dict[str, Any]:
    if len(stamps) < 2:
        return {
            "frames": len(stamps),
            "fps": 0.0,
            "gap_gt_50ms": 0,
            "gap_p50_ms": None,
            "gap_p95_ms": None,
            "gap_max_ms": None,
            "first_ns": stamps[0] if stamps else None,
            "last_ns": stamps[-1] if stamps else None,
        }
    gaps = [(b - a) / 1e6 for a, b in pairwise(stamps)]
    fps = (len(stamps) - 1) * NS / (stamps[-1] - stamps[0])
    return {
        "frames": len(stamps),
        "fps": round(fps, 3),
        "gap_gt_50ms": sum(g > GAP_REVIEW_MS for g in gaps),
        "gap_p50_ms": round(_median(gaps) or 0.0, 3),
        "gap_p95_ms": round(_p95(gaps) or 0.0, 3),
        "gap_max_ms": round(max(gaps), 3),
        "first_ns": stamps[0],
        "last_ns": stamps[-1],
    }


def _stage_keys(stages: dict[str, Any]) -> tuple[str, ...]:
    """原片保留整次抓放。H 是抬稳后、开始搬运前的最后一帧。"""
    return PICK_STAGE_KEYS if stages.get("H") is not None else STAGE_KEYS


def _stage_qc_issues(
    rows: list[Any], stages: dict[str, int | None], total_frames: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """阶段顺序、阶段帧同步与 E 后约 1 秒观察检查。rows 支持属性或字典。"""
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    if any(stages.get(k) is None for k in STAGE_KEYS):
        return errors, warnings
    keys = _stage_keys(stages)
    values = [stages[k] for k in keys]
    if not all(type(v) is int for v in values):
        errors.append(_issue("stage_type", f"阶段帧需为整数，收到 {values}"))
        return errors, warnings
    if any(v < 0 or v >= total_frames for v in values):
        errors.append(_issue("stage_order", f"S..E={values} 超出 0..{total_frames - 1}"))
        return errors, warnings
    if not all(a < b for a, b in pairwise(values)):
        errors.append(
            _issue(
                "stage_order",
                f"须满足 0 ≤ {' < '.join(keys)} < {total_frames}，收到 {values}",
            )
        )
        return errors, warnings
    if total_frames - 1 - stages["E"] < FPS:
        warnings.append(
            _issue(
                "short_tail",
                f"E 后仅 {total_frames - 1 - stages['E']} 帧，不足约 1 秒观察时间",
            )
        )
    for name in keys:
        idx = stages[name]
        row = rows[idx]
        top_frame = row["top_frame"] if isinstance(row, dict) else row.top_frame
        wrist_frame = row["wrist_frame"] if isinstance(row, dict) else row.wrist_frame
        top_age = row["top_age_ms"] if isinstance(row, dict) else row.top_age_ms
        wrist_age = row["wrist_age_ms"] if isinstance(row, dict) else row.wrist_age_ms
        skew = row["skew_ms"] if isinstance(row, dict) else row.skew_ms
        gap = row["control_gap"] if isinstance(row, dict) else row.control_gap
        ok = row["write_ok"] if isinstance(row, dict) else row.write_ok
        t_obs = row["t_obs_ns"] if isinstance(row, dict) else row.t_obs_ns
        missing = []
        if top_frame is None:
            missing.append("主摄缺帧")
        if wrist_frame is None:
            missing.append("腕摄缺帧")
        if gap or t_obs is None:
            missing.append("无控制记录")
        if not ok:
            missing.append("写失败")
        if missing:
            errors.append(_issue("stage_missing_frame", f"{name} 帧 {idx}：{'，'.join(missing)}"))
            continue
        ages = [a for a in (top_age, wrist_age) if a is not None]
        problems = []
        if ages and max(ages) > MAX_SYNC_MS:
            problems.append(f"图像年龄最大 {max(ages):.1f} ms")
        if skew is not None and skew > MAX_SYNC_MS:
            problems.append(f"双摄时差 {skew:.1f} ms")
        if problems:
            detail = f"{name} 帧 {idx}：{'，'.join(problems)}（超过 {MAX_SYNC_MS} ms）"
            if name in ("G", "L", "R"):
                errors.append(_issue("stage_sync", detail))
            else:
                warnings.append(_issue("stage_sync_review", detail))
    return errors, warnings


def qc_episode(
    views: dict[str, list[int]],
    motion: dict[str, Any],
    rows: list[AlignedRow],
    stages: dict[str, int | None] | None = None,
    *,
    view_scope: str = "跟随段",
) -> dict[str, Any]:
    hard: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    # 预览可能早于控制数秒，停机之后还有录像收尾。只用跟随区间的原始相机
    # 时间戳做门槛检查，保留全片诊断。不能用已重采样的 30 Hz 对齐窗反推帧率。
    times = [frame["t_obs_ns"] for frame in motion["frames"]]
    stats: dict[str, Any] = {
        "views": {},
        "recording_views": {view: _view_stats(views[view]) for view in VIEWS},
    }
    for view in VIEWS:
        stamps = views[view]
        start, stop = bisect_left(stamps, times[0]), bisect_right(stamps, times[-1])
        # 极短片段首窗可能配对到控制起点前一帧，只补入一帧新鲜的因果观测。
        if stop - start == 1 and start and times[0] - stamps[start - 1] <= round(NS / FPS):
            start -= 1
        active = stamps[start:stop]
        item = _view_stats(active)
        stats["views"][view] = item
        if len(active) < 2 or (len(active) - 1) * NS < MIN_FPS * (active[-1] - active[0]):
            hard.append(
                _issue(
                    "fps_low",
                    f"{VIEW_LABELS[view]}{view_scope}有效帧率 {item['fps']:.2f} FPS < {MIN_FPS}",
                )
            )
        # 只统计首末相机帧之间的 FPS 会漏掉两端长时间无画面的异常。
        if active and max(active[0] - times[0], times[-1] - active[-1]) > GAP_REVIEW_MS * 1e6:
            hard.append(
                _issue("view_coverage", f"{VIEW_LABELS[view]}{view_scope}开头或结尾缺图超过 {GAP_REVIEW_MS:g} ms")
            )
        if item["gap_gt_50ms"] > 0:
            warnings.append(
                _issue(
                    "frame_gap",
                    f"{VIEW_LABELS[view]}{view_scope}有 {item['gap_gt_50ms']} 次 >{GAP_REVIEW_MS:g} ms 间隔"
                    f"（最大 {item['gap_max_ms']:.1f} ms）",
                )
            )

    span = times[-1] - times[0] if len(times) > 1 else 0
    control_hz = (len(times) - 1) * NS / span if span > 0 else 0.0
    stats["control"] = {
        "frames": len(times),
        "hz": round(control_hz, 3),
        "write_failed": sum(1 for frame in motion["frames"] if not frame.get("write_ok")),
        "dropped": motion["dropped"],
        "invalid_events": motion["invalid"],
        "ignored_tail_seq": motion.get("ignored_tail_seq"),
        "stop_reason": motion["stop_reason"],
        "t_first_ns": times[0],
        "t_last_ns": times[-1],
    }
    if control_hz < MIN_CONTROL_HZ:
        hard.append(_issue("control_fps_low", f"控制循环 {control_hz:.2f} Hz < {MIN_CONTROL_HZ} Hz"))
    if motion["invalid"] or motion["stop_reason"] is None or motion.get("sequence_error"):
        hard.append(_issue("incomplete_log", "控制帧时间戳、序号、帧总数或停止记录异常，请复核原始 JSONL"))
    if (seq := motion.get("ignored_tail_seq")) is not None:
        warnings.append(_issue("ignored_tail", f"操作中断且已确认卸力，第 {seq} 帧未尝试写入，仅保留在原日志"))
    if motion.get("release_verified") is False:
        hard.append(_issue("release_failed", "停机卸力复核未通过"))
    if motion["dropped"] > 0:
        hard.append(_issue("log_dropped", f"运动日志写入滞后，丢失 {motion['dropped']} 条记录"))

    gaps = sum(1 for row in rows if row.control_gap)
    valid_rows = [row for row in rows if not row.control_gap]
    missing_top = sum(1 for row in valid_rows if row.top_frame is None)
    missing_wrist = sum(1 for row in valid_rows if row.wrist_frame is None)
    repeat_top = sum(1 for row in valid_rows if row.top_repeat)
    repeat_wrist = sum(1 for row in valid_rows if row.wrist_repeat)
    write_fail = sum(1 for row in valid_rows if not row.write_ok)
    bad_state = sum(1 for row in valid_rows if row.state is None)
    bad_action = sum(1 for row in valid_rows if row.action is None)
    ages = [age for row in valid_rows for age in (row.top_age_ms, row.wrist_age_ms) if age is not None]
    skews = [row.skew_ms for row in valid_rows if row.skew_ms is not None]
    age_over = sum(age > MAX_SYNC_MS for age in ages)
    skew_over = sum(skew > MAX_SYNC_MS for skew in skews)

    top_before = bisect_left(views["top"], rows[0].t_window_ns)
    wrist_before = bisect_left(views["wrist"], rows[0].t_window_ns)
    stats["alignment"] = {
        "frames": len(rows),
        "duration_s": round(len(rows) / FPS, 3),
        "gap_windows": gaps,
        "missing_top": missing_top,
        "missing_wrist": missing_wrist,
        "repeat_top": repeat_top,
        "repeat_wrist": repeat_wrist,
        "write_failed_windows": write_fail,
        "state_missing": bad_state,
        "action_missing": bad_action,
        "max_age_ms": round(max(ages), 3) if ages else None,
        "p95_age_ms": round(_p95(ages), 3) if ages else None,
        "max_skew_ms": round(max(skews), 3) if skews else None,
        "p95_skew_ms": round(_p95(skews), 3) if skews else None,
        "age_over_33_3ms": age_over,
        "skew_over_33_3ms": skew_over,
        "frames_before_start": {"top": top_before, "wrist": wrist_before},
    }
    if gaps:
        hard.append(_issue("control_gap", f"{gaps} 个 30 Hz 窗没有控制记录（空窗）"))
    if missing_top or missing_wrist:
        hard.append(_issue("frame_missing", f"配对缺帧：主摄 {missing_top} 窗，腕摄 {missing_wrist} 窗"))
    # 60 Hz 中的失败不能被 30 Hz 抽样遗漏。
    if (failures := stats["control"]["write_failed"]) or write_fail:
        hard.append(_issue("write_failed", f"{failures} 个控制周期写入未成功，涉及 {write_fail} 个对齐窗"))
    if bad_state or bad_action:
        hard.append(_issue("state_action_missing", f"状态缺失 {bad_state} 帧，动作缺失 {bad_action} 帧"))
    if repeat_top or repeat_wrist:
        warnings.append(
            _issue(
                "frame_repeat",
                f"复用上一帧：主摄 {repeat_top} 窗，腕摄 {repeat_wrist} 窗",
            )
        )
    if age_over:
        warnings.append(
            _issue("image_age", f"{age_over} 路次图像年龄 >{MAX_SYNC_MS} ms（最大 {max(ages):.1f} ms）")
        )
    if skew_over:
        warnings.append(
            _issue(
                "dual_camera_skew", f"{skew_over} 窗双摄时差 >{MAX_SYNC_MS} ms（最大 {max(skews):.1f} ms）"
            )
        )
    if stages:
        extra_hard, extra_warn = _stage_qc_issues(rows, stages, len(rows))
        hard.extend(extra_hard)
        warnings.extend(extra_warn)
    return {"hard_errors": hard, "warnings": warnings, "stats": stats}


def pick_clip_qc(data: dict, s: int, h: int) -> dict:
    """按实际入片的原始相机、控制时间戳质检，包含 S 和 H。"""
    rows = data["rows"][s : h + 1]
    views = {
        name: stamps[getattr(rows[0], name + "_frame") : getattr(rows[-1], name + "_frame") + 1]
        for name, stamps in data["views"].items()
    }
    motion = data["motion"]
    frames = motion["frames"][rows[0].control_index : rows[-1].control_index + 1]
    return qc_episode(views, dict(motion, frames=frames, ignored_tail_seq=None), rows, view_scope=" S–H 段")


def _pick_errors(qc: dict) -> list:
    """全程仅相机平均帧率可由 S–H 实测替代，其他硬错仍然阻断。"""
    if "pick" not in qc:
        return qc["hard_errors"]
    return [e for e in qc["hard_errors"] if e["code"] != "fps_low"] + qc["pick"]["hard_errors"]


def _check_pick_quality(qc: dict, data: dict, stages: dict) -> None:
    if any(e["code"] != "fps_low" for e in qc["hard_errors"]):
        return
    qc["pick"] = pick_clip_qc(data, stages["S"], stages["H"])
    qc["pick_only"] = bool(qc["hard_errors"]) and not _pick_errors(qc)


# ── 阶段帧与状态 ────────────────────────────────────────────────────────────
def parse_stage_text(text: str, total_frames: int | None = None) -> dict[str, int]:
    parts = [part.strip() for part in text.split(",")]
    keys = PICK_STAGE_KEYS if len(parts) == 7 else STAGE_KEYS
    if len(parts) != len(keys):
        raise ValueError("--frames 需要 6 个整数 S,G,L,B,R,E 或 7 个整数 S,G,L,H,B,R,E")
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"阶段帧必须为整数：{text!r}") from exc
    stages = dict(zip(keys, values, strict=True))
    if list(values) != sorted(values) or len(set(values)) != len(values):
        raise ValueError(f"须满足 0 ≤ {' < '.join(keys)}，收到 {values}")
    if any(v < 0 for v in values):
        raise ValueError("阶段帧不能为负")
    if total_frames is not None and values[-1] >= total_frames:
        raise ValueError(f"E={values[-1]} 超出总帧数 {total_frames}（应为 0..{total_frames - 1}）")
    return stages


def _stages_complete(stages: dict[str, Any]) -> bool:
    return all(type(stages.get(key)) is int for key in STAGE_KEYS)


def _status_for(qc: dict[str, Any], stages: dict[str, Any]) -> str:
    if qc.get("hard_errors"):
        return "待复核"
    if _stages_complete(stages):
        return "待复核"  # 阶段帧齐全且自动质检无硬错，仍需人工确认入框/无干预后才能标「合格」
    return "待标注"


def _stage_details(rows: list[Any], stages: dict[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    for name in _stage_keys(stages):
        idx = stages.get(name)
        if type(idx) is int and 0 <= idx < len(rows):
            row = rows[idx]
            get = row.get if isinstance(row, dict) else lambda k, r=row: getattr(r, k)
            details[name] = {
                "frame_index": idx,
                "t_obs_ns": get("t_obs_ns"),
                "top_frame": get("top_frame"),
                "wrist_frame": get("wrist_frame"),
                "top_age_ms": get("top_age_ms"),
                "wrist_age_ms": get("wrist_age_ms"),
                "skew_ms": get("skew_ms"),
            }
    return details


def _identifier(value: str) -> str:
    """批次和试次必须是输出目录下的单个文件名。"""
    if not value.strip() or value in {".", ".."} or Path(value).name != value or "\\" in value:
        raise argparse.ArgumentTypeError("编号不能是路径或空值")
    return value


def _normalize_dataset_id(value: str) -> str:
    value = value.strip()
    parts = value.split("/")
    if len(parts) != 2 or any(p in {"", ".", ".."} for p in parts) or any(c.isspace() for c in value):
        raise ValueError(f"dataset_id 应为不含空格的 '用户/名称' 形式，收到 {value!r}")
    return value


def _validate_meta(meta: dict[str, Any]) -> None:
    split = meta["split"]
    if split not in SPLIT_PREFIX:
        raise ValueError(f"未知用途 split={split!r}")
    if meta["cube"] not in CUBE_CHOICES or meta["box"] not in BOX_CHOICES:
        raise ValueError("布局需为 P1–P5 与 B1–B3")
    frozen = (meta["cube"], meta["box"]) in FROZEN
    if split == "acceptance" and not frozen:
        raise ValueError("验收（acceptance）必须使用冻结布局 P1/B3、P2/B1、P3/B2、P4/B3、P5/B1")
    if split != "acceptance" and frozen:
        allowed = "、".join(f"{c}/{b}" for c, b in sorted(FROZEN))
        raise ValueError(f"{meta['cube']}/{meta['box']} 是冻结验收组合（{allowed}），只能用于 acceptance")
    trial = meta["trial_id"]
    if not isinstance(trial, str) or not trial or trial.strip() != trial or any(c.isspace() for c in trial):
        raise ValueError(f"trial_id 应为无空格非空字符串，收到 {trial!r}")
    match = re.fullmatch(r"(PIL|T|V|D|A)[0-9]+", trial)
    if match:
        purpose = next(k for k, v in SPLIT_PREFIX.items() if v == match.group(1))
        if purpose != split:
            raise ValueError(
                f"试次编号 {trial} 属于 {purpose}，与用途 {split} 不符"
                f"（PIL=pilot、T=train、V=val、D=control、A=acceptance）"
            )
    if not isinstance(meta["batch_id"], str) or not meta["batch_id"].strip():
        raise ValueError("batch_id 不能为空")
    _normalize_dataset_id(meta["dataset_id"])


def _next_trial_id(out_root: Path, split: str) -> str:
    prefix = SPLIT_PREFIX[split]
    highest = 0
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    if out_root.is_dir():
        for path in out_root.glob("*/sessions/*.json"):
            match = pattern.match(path.stem)
            if match:
                highest = max(highest, int(match.group(1)))
    return f"{prefix}{highest + 1:02d}"


def _find_existing_trial(out_root: Path, trial_id: str) -> Path | None:
    if out_root.is_dir():
        for path in out_root.glob("*/sessions/*.json"):
            if path.stem == trial_id:
                return path
    return None


# ── 会话文件读写 ────────────────────────────────────────────────────────────
def _session_path(out_root: Path, batch_id: str, trial_id: str) -> Path:
    return out_root / batch_id / "sessions" / f"{trial_id}.json"


def _new_trial_path(out_root: Path, meta: dict[str, Any], force: bool) -> Path:
    """提前检查试次编号，避免录完才发现记录重名。"""
    path = _session_path(out_root, meta["batch_id"], meta["trial_id"])
    if not force:
        existing = _find_existing_trial(out_root, meta["trial_id"])
        if existing is not None:
            raise ValueError(f"试次 {meta['trial_id']} 已存在于 {existing}，请换编号")
    return path


def _session_dir(out_root: Path, batch_id: str, trial_id: str) -> Path:
    return out_root / batch_id / "sessions" / trial_id


def _write_alignment_csv(path: Path, rows: list[AlignedRow], motion: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ALIGNMENT_FIELDS))
        writer.writeheader()
        for row in rows:
            seq = None
            if motion is not None and row.control_index is not None:
                seq = motion["frames"][row.control_index].get("seq")
            writer.writerow(
                {
                    "frame_index": row.frame_index,
                    "t_window_ns": row.t_window_ns,
                    "t_obs_ns": "" if row.t_obs_ns is None else row.t_obs_ns,
                    "control_seq": "" if seq is None else seq,
                    "top_frame": "" if row.top_frame is None else row.top_frame,
                    "top_time_ns": "" if row.top_time_ns is None else row.top_time_ns,
                    "wrist_frame": "" if row.wrist_frame is None else row.wrist_frame,
                    "wrist_time_ns": "" if row.wrist_time_ns is None else row.wrist_time_ns,
                    "top_age_ms": _fmt_float(row.top_age_ms),
                    "wrist_age_ms": _fmt_float(row.wrist_age_ms),
                    "skew_ms": _fmt_float(row.skew_ms),
                    "top_repeat": _bool_text(row.top_repeat),
                    "wrist_repeat": _bool_text(row.wrist_repeat),
                    "write_ok": _bool_text(row.write_ok),
                    "control_gap": _bool_text(row.control_gap),
                    "missing_top": _bool_text(row.top_frame is None),
                    "missing_wrist": _bool_text(row.wrist_frame is None),
                }
            )


def _control_entry(trial_id: str, row: AlignedRow, rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "trial_id": trial_id,
        "seq": rec.get("seq"),
        "frame_index": row.frame_index,
        "t_window_ns": row.t_window_ns,
        "t_state_ns": rec.get("t_state_ns"),
        "t_obs_ns": rec.get("t_obs_ns"),
        "t_request_ns": rec.get("t_request_ns"),
        "t_write_ns": rec.get("t_write_ns"),
        "state": row.state,
        "action": row.action,
        "action_sent": row.action_sent,
        "write_ok": row.write_ok,
        "command": rec.get("command"),
        "command_raw": rec.get("command_raw"),
        "current_raw": rec.get("current_raw"),
        "load_raw": rec.get("load_raw"),
        "j6_state": rec.get("j6_state"),
        "j6_contact_raw": rec.get("j6_contact_raw"),
        "j6_contact_reason": rec.get("j6_contact_reason"),
        "j6_relief_raw": rec.get("j6_relief_raw"),
        "limited": rec.get("limited"),
    }


def _write_control_jsonl(path: Path, trial_id: str, rows: list[AlignedRow], motion: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            if row.control_index is None:
                continue
            rec = motion["frames"][row.control_index]
            entry = _control_entry(trial_id, row, rec)
            stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")


def _load_alignment_objs(path: Path) -> list[SimpleNamespace]:
    if not path.is_file():
        raise ValueError(f"找不到对齐表 {path}")
    rows: list[SimpleNamespace] = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            rows.append(
                SimpleNamespace(
                    frame_index=int(row["frame_index"]),
                    t_window_ns=int(row["t_window_ns"]),
                    t_obs_ns=_opt_int(row.get("t_obs_ns")),
                    control_seq=_opt_int(row.get("control_seq")),
                    top_frame=_opt_int(row.get("top_frame")),
                    top_time_ns=_opt_int(row.get("top_time_ns")),
                    wrist_frame=_opt_int(row.get("wrist_frame")),
                    wrist_time_ns=_opt_int(row.get("wrist_time_ns")),
                    top_age_ms=_opt_float(row.get("top_age_ms")),
                    wrist_age_ms=_opt_float(row.get("wrist_age_ms")),
                    skew_ms=_opt_float(row.get("skew_ms")),
                    top_repeat=row.get("top_repeat") == "true",
                    wrist_repeat=row.get("wrist_repeat") == "true",
                    write_ok=row.get("write_ok") == "true",
                    control_gap=row.get("control_gap") == "true",
                )
            )
    if not rows:
        raise ValueError(f"对齐表为空：{path}")
    if len(rows) != rows[-1].frame_index + 1:
        raise ValueError(f"对齐表帧号不连续：{path}")
    return rows


def _print_summary(session: dict[str, Any], session_json: Path | None = None) -> None:
    qc = session["qc"]
    stats = qc["stats"]
    views = stats["views"]
    control = stats["control"]
    align = stats["alignment"]
    stages = session["stages"]
    stage_text = " ".join(f"{key}={stages.get(key, '-')}" for key in _stage_keys(stages))
    parts = [
        f"试次 {session['trial_id']} [{session['status']}] {session['split']} {session['cube']}/{session['box']}",
        f"{session['total_frames']}帧/{align['duration_s']:.1f}s 主摄{views['top']['fps']:.2f} 腕摄{views['wrist']['fps']:.2f} 控制{control['hz']:.2f}Hz",
        f"空窗{align['gap_windows']} 缺帧{align['missing_top']}/{align['missing_wrist']} 写败{align['write_failed_windows']} "
        f"复用{align['repeat_top']}/{align['repeat_wrist']} 年龄max {align['max_age_ms']}ms 时差max {align['max_skew_ms']}ms",
        f"阶段 {stage_text}",
    ]
    issues = [f"✗[{i['code']}] {i['detail']}" for i in qc["hard_errors"]] + [
        f"![{i['code']}] {i['detail']}" for i in qc["warnings"]
    ]
    if "pick" in qc:
        parts.append("仅 S–H 通过，完整取放未通过" if qc["pick_only"] else "已另查 S–H")
        issues.extend(f"✗[S–H] {i['detail']}" for i in qc["pick"]["hard_errors"])
    if issues:
        parts.append("问题 " + "；".join(issues))
    if session_json is not None:
        parts.append(f"记录 {session_json}")
    print(" | ".join(parts))


def _save_session(path: Path, session: dict[str, Any]) -> None:
    """导入、人工复核和自动建议使用同一份试次状态。"""
    summary = {key: session[key] for key in ("trial_id", "batch_id", "status", "stages", "qc")}
    for target, data in ((path.with_suffix("") / "qc.json", summary), (path, session)):
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _source_hashes(video_dir: Path, log: Path) -> dict[str, str]:
    """防止复核后同帧数的录像或动作被替换。"""
    sources = {f"{view}.mp4": video_dir / f"{view}.mp4" for view in VIEWS}
    sources.update({"时间戳.csv": video_dir / "时间戳.csv", "motion_log": log})
    result = {}
    for name, path in sources.items():
        with path.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def ingest_episode(
    repo: Path,
    out_root: Path,
    video_dir: Path,
    motion_log: Path | None,
    meta: dict[str, Any],
    stages_text: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """整理一条视频目录：解析时间戳与运动日志 → 对齐 → 质检 → 写会话文件。"""
    _validate_meta(meta)
    video_dir = video_dir.expanduser().resolve()
    if not video_dir.is_dir():
        raise ValueError(f"录像目录不存在：{video_dir}")
    for view in VIEWS:
        if not (video_dir / f"{view}.mp4").is_file():
            raise ValueError(
                f"{video_dir} 缺少 {view}.mp4；--measure-only 测速目录不能作为示教数据，请用 video --teleop 完整录像"
            )
    motion_path = motion_log.expanduser().resolve() if motion_log else find_motion_log(video_dir)
    data = compute_episode(video_dir, motion_path)
    views, motion, rows = data["views"], data["motion"], data["rows"]
    stages: dict[str, int | None] = dict.fromkeys(STAGE_KEYS)
    if stages_text:
        stages.update(parse_stage_text(stages_text, len(rows)))
    qc = qc_episode(views, motion, rows, stages)
    status = _status_for(qc, stages)
    session_json = _new_trial_path(out_root, meta, force)
    config = _read_config(repo)
    task = meta.get("task") or config["task"]
    session: dict[str, Any] = {
        "version": 1,
        "protocol": PROTOCOL_VERSION,
        "alignment_mode": "causal_pair_v2",
        "trial_id": meta["trial_id"],
        "batch_id": meta["batch_id"],
        "dataset_id": meta["dataset_id"],
        "split": meta["split"],
        "source": "real",
        "cube": meta["cube"],
        "box": meta["box"],
        "status": status,
        "task": task,
        "config_id": meta.get("config_id", "C01"),
        "calibration_id": meta.get("calibration_id", "C01"),
        "operator": meta.get("operator", ""),
        "reviewer": meta.get("reviewer", ""),
        "notes": meta.get("notes", ""),
        "created_at": _iso(),
        "updated_at": _iso(),
        "video_dir": str(video_dir),
        "motion_log": str(motion_path),
        "video_id": motion["video_id"],
        "source_sha256": _source_hashes(video_dir, motion_path),
        "fps": FPS,
        "total_frames": len(rows),
        "stages": stages,
        "stage_details": _stage_details(rows, stages),
        "qc": qc,
        "tools": {
            "script": "scripts/DualArmLab/manual_collect.py",
            "repo_commit": _git_commit(repo),
        },
    }
    folder = _session_dir(out_root, meta["batch_id"], meta["trial_id"])
    folder.mkdir(parents=True, exist_ok=True)
    _write_alignment_csv(folder / "alignment.csv", rows, motion)
    _write_control_jsonl(folder / "control.jsonl", meta["trial_id"], rows, motion)
    _save_session(session_json, session)
    _print_summary(session, session_json)
    return session


# ── 标注 ────────────────────────────────────────────────────────────────────
def _apply_stages(
    out_root: Path,
    batch_id: str,
    trial_id: str,
    stages: dict[str, int] | None,
    mark: str | None = None,
) -> dict[str, Any]:
    path = _session_path(out_root, batch_id, trial_id)
    if not path.is_file():
        raise ValueError(f"找不到试次记录 {path}")
    session = json.loads(path.read_text(encoding="utf-8"))
    if stages is not None:
        if not all(type(v) is int for v in stages.values()):
            raise ValueError("阶段帧必须全部为整数")
        parse_stage_text(",".join(str(stages[k]) for k in _stage_keys(stages)), session["total_frames"])
    else:
        stages = session["stages"].copy()
    if mark == "合格" and not _stages_complete(stages):
        raise ValueError("阶段帧未标全，不能标为合格")
    rows = _load_alignment_objs(_session_dir(out_root, batch_id, trial_id) / "alignment.csv")
    if len(rows) != session["total_frames"]:
        raise ValueError("alignment.csv 与记录的 total_frames 不一致")
    qc = session["qc"]
    qc["hard_errors"] = [e for e in qc.get("hard_errors", []) if e.get("code") not in STAGE_CODES]
    qc["warnings"] = [e for e in qc.get("warnings", []) if e.get("code") not in STAGE_CODES]
    if _stages_complete(stages):
        extra_hard, extra_warn = _stage_qc_issues(rows, stages, session["total_frames"])
        qc["hard_errors"].extend(extra_hard)
        qc["warnings"].extend(extra_warn)
    qc.pop("pick", None)
    qc.pop("pick_only", None)
    if _stages_complete(stages) and stages.get("H") is not None and mark != "留档":
        video, log = Path(session["video_dir"]), Path(session["motion_log"])
        if session.get("source_sha256") and _source_hashes(video, log) != session["source_sha256"]:
            raise ValueError("原片或日志已变化，请重新登记")
        data = compute_episode(video, log, legacy="alignment_mode" not in session)
        if len(data["rows"]) != session["total_frames"]:
            raise ValueError("原片对齐帧数已变化，请重新登记")
        _check_pick_quality(qc, data, stages)
    status = _status_for(qc, stages)
    if mark == "留档":
        status = "留档"
    elif mark == "待复核":
        status = "待复核"
    elif mark == "合格":
        if errors := _pick_errors(qc):
            raise ValueError(f"存在硬性问题，不能标为合格：{errors}")
        status = "合格"
    elif mark is not None and mark not in ("待标注",):
        raise ValueError(f"未知 --mark {mark!r}，可选 合格 / 待复核 / 留档")
    session["stages"] = stages
    session["stage_details"] = _stage_details(rows, stages)
    session["qc"] = qc
    session["status"] = status
    session["updated_at"] = _iso()
    if mark == "留档" and session.get("reviewer") is None:
        session["reviewer"] = ""
    _save_session(path, session)
    _print_summary(session, path)
    return session


def _annotate_tk(
    session: dict[str, Any],
    video_dir: Path,
    total: int,
    initial: dict[str, int | None],
    align_rows: list[Any],
) -> dict[str, int] | None:
    """OpenCV 无 GUI 后端（仓库默认 headless 包）时的 tkinter 标注窗口。"""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    try:
        import tkinter as tk  # type: ignore

        from PIL import Image, ImageTk  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "tkinter 或 Pillow 不可用，无法打开标注窗口；也可改用 --frames S,G,L,B,R,E 直接填写阶段帧"
        ) from exc

    caps = {view: _ReviewVideo(video_dir / f"{view}.mp4") for view in VIEWS}

    stages: dict[str, int | None] = {key: initial.get(key) for key in PICK_STAGE_KEYS}
    state: dict[str, Any] = {"index": 0, "playing": False, "after": None, "result": None}
    cache: dict[int, dict[str, Any]] = {}
    keep: list[Any] = []
    attrs = {"top": "top_frame", "wrist": "wrist_frame"}

    def frames_at(i: int) -> dict[str, Any]:
        if i in cache:
            return cache[i]
        images = {}
        row = align_rows[i]
        for view in VIEWS:
            file_no = getattr(row, attrs[view])
            if file_no is None:
                images[view] = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
                continue
            images[view] = caps[view].get_bgr(int(file_no))
        if len(cache) > 12:
            cache.pop(next(iter(cache)))
        cache[i] = images
        return images

    root = tk.Tk()
    root.title("DualArmLab stage annotate")
    root.configure(bg="black")
    screen_w = root.winfo_screenwidth()
    scale = min(1.0, max(0.4, (screen_w - 80) / (IMAGE_SHAPE[1] * 2)))
    img_w = max(1, round(IMAGE_SHAPE[1] * scale))
    img_h = max(1, round(IMAGE_SHAPE[0] * scale))

    header_var = tk.StringVar()
    header = tk.Label(root, textvariable=header_var, bg="black", fg="white", anchor="w", padx=8, pady=4)
    header.pack(fill="x")
    help_label = tk.Label(
        root,
        text="空格 播放/暂停 | a/d 或 ←/→ 逐帧 | s g l [h] b r e 标当前帧 | x 清空 | w/Enter 保存 | q/Esc 不保存退出",
        bg="black",
        fg="#b4dcff",
        anchor="w",
        padx=8,
    )
    help_label.pack(fill="x")
    canvas = tk.Canvas(root, width=img_w * 2, height=img_h, bg="black", highlightthickness=0)
    canvas.pack()

    def render() -> None:
        index = state["index"]
        header_var.set(
            f"帧 {index}/{total - 1}   "
            + "  ".join(f"{k}={'-' if stages.get(k) is None else stages[k]}" for k in PICK_STAGE_KEYS)
        )
        try:
            images = frames_at(index)
        except Exception as exc:
            header_var.set(f"解码失败：{exc}")
            return
        canvas.delete("all")
        keep.clear()
        for pos, view in enumerate(VIEWS):
            rgb = cv2.cvtColor(images[view], cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((img_w, img_h), Image.Resampling.LANCZOS))
            keep.append(photo)
            x0 = pos * img_w
            canvas.create_image(x0, 0, anchor="nw", image=photo)
            canvas.create_text(
                x0 + 8,
                img_h - 10,
                anchor="sw",
                text=VIEW_LABELS[view],
                fill="#78ff78",
                font=("TkDefaultFont", 11, "bold"),
            )
            for key, value in stages.items():
                if value == index:
                    canvas.create_text(
                        x0 + 10, 8, anchor="nw", text=key, fill="#ff3030", font=("TkDefaultFont", 26, "bold")
                    )

    def stop_play() -> None:
        state["playing"] = False
        if state["after"] is not None:
            root.after_cancel(state["after"])
            state["after"] = None

    def tick() -> None:
        if not state["playing"]:
            return
        if state["index"] >= total - 1:
            stop_play()
            return
        state["index"] += 1
        render()
        state["after"] = root.after(33, tick)

    def toggle_play() -> None:
        if state["playing"]:
            stop_play()
        else:
            if state["index"] >= total - 1:
                state["index"] = 0
            state["playing"] = True
            tick()

    def step(delta: int) -> None:
        stop_play()
        state["index"] = max(0, min(total - 1, state["index"] + delta))
        render()

    def cancel() -> None:
        stop_play()
        state["result"] = None
        root.destroy()

    def save() -> None:
        values = [stages.get(k) for k in _stage_keys(stages)]
        if not all(type(v) is int for v in values):
            header_var.set(
                "阶段帧未标全："
                + "  ".join(f"{k}={'-' if stages.get(k) is None else stages[k]}" for k in PICK_STAGE_KEYS)
            )
            return
        try:
            parse_stage_text(",".join(str(v) for v in values), total)
        except ValueError as exc:
            header_var.set(f"无法保存：{exc}")
            return
        stop_play()
        state["result"] = {k: stages[k] for k in _stage_keys(stages)}
        root.destroy()

    def on_key(event: Any) -> None:
        key = event.keysym
        ch = event.char.lower() if event.char else ""
        if key == "space":
            toggle_play()
        elif key in ("Right", "d"):
            step(1)
        elif key in ("Left", "a"):
            step(-1)
        elif len(ch) == 1 and ch in "sglhbre":
            stop_play()
            stages[ch.upper()] = state["index"]
            print(f"  {ch.upper()} = {state['index']}", flush=True)
            render()
        elif len(ch) == 1 and ch == "x":
            stop_play()
            stages.clear()
            stages.update(dict.fromkeys(PICK_STAGE_KEYS))
            print("  已清空阶段帧", flush=True)
            render()
        elif ch == "w" or key in ("Return", "KP_Enter"):
            save()
        elif key in ("q", "Escape") or ch == "q":
            print("  已退出标注，未保存。", flush=True)
            cancel()

    root.bind("<Key>", on_key)
    root.protocol("WM_DELETE_WINDOW", cancel)
    root.focus_force()
    render()
    try:
        root.mainloop()
    finally:
        stop_play()
        for cap in caps.values():
            cap.close()
    return state["result"]


def _annotate_interactive(
    session: dict[str, Any], video_dir: Path, align_rows: list[Any]
) -> dict[str, int] | None:
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "交互标注需要 opencv-python；也可改用 --frames S,G,L,B,R,E 直接填写阶段帧"
        ) from exc
    total = session["total_frames"]
    if len(align_rows) != total:
        raise RuntimeError("alignment.csv 与 total_frames 不一致，无法按对齐帧号标注")
    caps = {view: _ReviewVideo(video_dir / f"{view}.mp4") for view in VIEWS}
    stages: dict[str, int | None] = {key: session.get("stages", {}).get(key) for key in PICK_STAGE_KEYS}
    index = 0
    playing = False
    cache: dict[int, dict[str, Any]] = {}
    attrs = {"top": "top_frame", "wrist": "wrist_frame"}

    def frames_at(i: int) -> dict[str, Any]:
        if i in cache:
            return cache[i]
        images = {}
        row = align_rows[i]
        for view in VIEWS:
            file_no = getattr(row, attrs[view])
            if file_no is None:
                images[view] = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
                continue
            images[view] = caps[view].get_bgr(int(file_no))
        if len(cache) > 12:
            cache.pop(next(iter(cache)))
        cache[i] = images
        return images

    def draw(i: int) -> Any:
        images = frames_at(i)
        canvas = np.zeros((IMAGE_SHAPE[0] + 76, IMAGE_SHAPE[1] * 2, 3), dtype=np.uint8)
        canvas[76 : 76 + IMAGE_SHAPE[0], 0 : IMAGE_SHAPE[1]] = images["top"]
        canvas[76 : 76 + IMAGE_SHAPE[0], IMAGE_SHAPE[1] :] = images["wrist"]
        header = f"frame {i}/{total - 1}   " + "  ".join(
            f"{k}={'-' if stages.get(k) is None else stages[k]}" for k in PICK_STAGE_KEYS
        )
        cv2.putText(canvas, header, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        help_text = "space play/pause | a/d step | s g l [h] b r e mark | x clear | w save | q quit"
        cv2.putText(
            canvas, help_text, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, "top", (8, 72 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 120), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            "wrist",
            (IMAGE_SHAPE[1] + 8, 72 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (120, 255, 120),
            1,
            cv2.LINE_AA,
        )
        for key, value in stages.items():
            if value == i:
                cv2.putText(
                    canvas, key, (12, 76 + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA
                )
                cv2.putText(
                    canvas,
                    key,
                    (IMAGE_SHAPE[1] + 12, 76 + 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA,
                )
        return canvas

    print(
        "交互标注：空格 播放/暂停；a/d 或方向键 逐帧；s g l [h] b r e 标当前帧；x 清空；w 保存；q 不保存退出。"
    )
    try:
        cv2.namedWindow("DualArmLab stage annotate", cv2.WINDOW_NORMAL)
    except cv2.error:
        for cap in caps.values():
            cap.close()
        print("当前 OpenCV 无图形界面支持（headless），改用 tkinter 标注窗口。", flush=True)
        initial = {key: stages.get(key) for key in PICK_STAGE_KEYS}
        return _annotate_tk(session, video_dir, total, initial, align_rows)
    try:
        while True:
            cv2.imshow("DualArmLab stage annotate", draw(index))
            wait_ms = 15 if playing else 0
            key = cv2.waitKey(wait_ms) & 0xFF
            if key == ord(" "):
                playing = not playing
                continue
            if playing and key == 255:
                index = min(total - 1, index + 1)
                if index == total - 1:
                    playing = False
                continue
            if key in (ord("d"), 83):
                playing = False
                index = min(total - 1, index + 1)
            elif key in (ord("a"), 81):
                playing = False
                index = max(0, index - 1)
            elif key in map(ord, ("s", "g", "l", "h", "b", "r", "e")):
                stages[chr(key).upper()] = index
                print(f"  {chr(key).upper()} = {index}", flush=True)
                playing = False
            elif key == ord("x"):
                stages = dict.fromkeys(PICK_STAGE_KEYS)
                print("  已清空阶段帧", flush=True)
            elif key in (ord("w"), 13):
                try:
                    values = [stages[k] for k in _stage_keys(stages)]
                    if not all(type(v) is int for v in values):
                        raise ValueError("阶段帧未标全")
                    parse_stage_text(",".join(str(v) for v in values), total)
                except ValueError as exc:
                    print(f"  无法保存：{exc}", flush=True)
                    continue
                return {k: stages[k] for k in _stage_keys(stages)}  # type: ignore[return-value]
            elif key in (ord("q"), 27):
                print("  已退出标注，未保存。")
                return None
    finally:
        for cap in caps.values():
            cap.close()
        with contextlib.suppress(Exception):
            cv2.destroyAllWindows()


# ── 导出 LeRobotDataset ─────────────────────────────────────────────────────
class VideoFrames:
    """按帧号顺序解码 MP4；帧号必须单调不减（对齐后天然满足）。"""

    def __init__(self, path: Path, expected: tuple[int, int, int] = IMAGE_SHAPE) -> None:
        try:
            import av  # type: ignore
        except ImportError as exc:
            raise RuntimeError("解码 MP4 需要 av，请在 dualarmlab 环境中运行导出") from exc
        if not path.is_file():
            raise ValueError(f"找不到视频 {path}")
        self.path = path
        self.expected = expected
        self.container = av.open(str(path))
        if not self.container.streams.video:
            self.container.close()
            raise ValueError(f"{path} 没有视频流")
        self.stream = self.container.streams.video[0]
        self.iterator = self.container.decode(self.stream)
        self.index = -1
        self.image = None

    def get(self, frame_index: int | None):
        if frame_index is None:
            raise ValueError(f"{self.path.name} 请求了缺失帧")
        if frame_index < self.index:
            raise ValueError(f"{self.path.name} 帧号回退：{frame_index} < {self.index}")
        while self.index < frame_index:
            try:
                frame = next(self.iterator)
            except StopIteration as exc:
                raise ValueError(f"{self.path.name} 帧号 {frame_index} 超出视频长度") from exc
            self.image = frame.to_ndarray(format="rgb24")
            self.index += 1
        if self.image is None or self.image.shape != self.expected:
            raise ValueError(
                f"{self.path.name} 第 {frame_index} 帧尺寸 "
                f"{None if self.image is None else self.image.shape}，需要 {self.expected}"
            )
        return self.image

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.container.close()


class _ReviewVideo:
    """复核与导出按相同帧序解码。可变帧率 MP4 按估算时间跳转可能读到错误帧。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.reader: VideoFrames | None = None

    def get_bgr(self, index: int):
        import cv2

        if self.reader is not None and index < self.reader.index:
            self.close()
        if self.reader is None:
            self.reader = VideoFrames(self.path)
        return cv2.cvtColor(self.reader.get(index), cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None


def _dataset_features() -> dict[str, Any]:
    vector = {"dtype": "float32", "shape": (6,), "names": list(AXES)}
    image = {
        "dtype": "video",
        "shape": IMAGE_SHAPE,
        "names": ["height", "width", "channels"],
    }
    return {
        "action": vector,
        "observation.state": vector,
        **{f"observation.images.{view}": image for view in VIEWS},
    }


def _episode_csv_row(session: dict[str, Any], episode_index: int | str = "") -> dict[str, Any]:
    stats = session.get("qc", {}).get("stats", {})
    views = stats.get("views", {})
    align = stats.get("alignment", {})
    control = stats.get("control", {})
    stages = session.get("stages", {})
    return {
        "trial_id": session.get("trial_id", ""),
        "batch_id": session.get("batch_id", ""),
        "dataset_id": session.get("dataset_id", ""),
        "episode_index": episode_index,
        "split": session.get("split", ""),
        "cube": session.get("cube", ""),
        "box": session.get("box", ""),
        "status": session.get("status", ""),
        "total_frames": session.get("total_frames", ""),
        **{key: "" if stages.get(key) is None else stages[key] for key in PICK_STAGE_KEYS},
        "quality_scope": "S-H" if session["qc"].get("pick_only") else "full",
        "top_fps": views.get("top", {}).get("fps", ""),
        "wrist_fps": views.get("wrist", {}).get("fps", ""),
        "top_gaps_gt_50ms": views.get("top", {}).get("gap_gt_50ms", ""),
        "wrist_gaps_gt_50ms": views.get("wrist", {}).get("gap_gt_50ms", ""),
        "control_hz": control.get("hz", ""),
        "gap_windows": align.get("gap_windows", ""),
        "write_failed": align.get("write_failed_windows", ""),
        "repeat_top": align.get("repeat_top", ""),
        "repeat_wrist": align.get("repeat_wrist", ""),
        "max_age_ms": align.get("max_age_ms", ""),
        "max_skew_ms": align.get("max_skew_ms", ""),
        "operator": session.get("operator", ""),
        "reviewer": session.get("reviewer", ""),
        "notes": session.get("notes", ""),
        "video_dir": session.get("video_dir", ""),
        "motion_log": session.get("motion_log", ""),
    }


def _add_dataset_frame(dataset: Any, np: Any, row: Any, top_img: Any, wrist_img: Any, task: str) -> None:
    if row.state is None or row.action is None:
        raise ValueError(f"帧 {row.frame_index} 缺少 state/action，不能写入数据集")
    dataset.add_frame(
        {
            "observation.images.top": top_img,
            "observation.images.wrist": wrist_img,
            "observation.state": np.asarray(row.state, dtype=np.float32),
            "action": np.asarray(row.action, dtype=np.float32),
            "task": task,
        }
    )


def _check_pick_sources(out_root: Path, eligible: list[dict[str, Any]]) -> None:
    """在写视频前排除混合机位、重复原片和同一数据根目录下的训练验证泄漏。"""
    if len({(s.get("config_id"), s.get("calibration_id")) for s in eligible}) != 1:
        raise ValueError("抓取专项不能混合配置号或标定版本，请分批导出")

    def identity(session: dict[str, Any]) -> tuple[str, str] | None:
        hashes = session.get("source_sha256") or {}
        if hashes.get("top.mp4") and hashes.get("wrist.mp4"):
            return hashes["top.mp4"], hashes["wrist.mp4"]
        return None

    seen: dict[tuple[str, str], str] = {}
    for session in eligible:
        source = identity(session)
        if source is None:
            raise ValueError(f"{session['trial_id']} 缺少双摄原片摘要，请重新导入")
        if source in seen:
            raise ValueError(f"{session['trial_id']} 和 {seen[source]} 使用同一对双摄原片")
        seen[source] = session["trial_id"]
    other = "val" if eligible[0]["split"] == "train" else "train"
    for path in out_root.glob("*/sessions/*.json"):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("status") != "合格" or item.get("split") != other:
            continue
        source = identity(item)
        if source and source in seen:
            raise ValueError(f"{seen[source]} 与 {path} 重复，训练和验证不能用同一对双摄原片")


def command_export(args: argparse.Namespace) -> None:
    repo = _repo_root()
    out_root = _resolve_out(args.output_root)
    batch_id = args.batch_id
    batch_dir = out_root / batch_id
    session_files = (
        sorted((batch_dir / "sessions").glob("*.json")) if (batch_dir / "sessions").is_dir() else []
    )
    if not session_files:
        raise ValueError(f"批次 {batch_id} 下没有试次记录：{batch_dir / 'sessions'}")
    sessions = [json.loads(path.read_text(encoding="utf-8")) for path in session_files]
    eligible = [s for s in sessions if s.get("status") == "合格"]
    skipped = [f"{s['trial_id']}({s.get('status')})" for s in sessions if s.get("status") != "合格"]
    if not eligible:
        raise ValueError(
            f"批次 {batch_id} 没有状态为「合格」的试次。先用 annotate 标阶段帧、用 report 查看问题。当前：{', '.join(skipped)}"
        )
    if not args.pick_only and any(s["qc"].get("pick_only") for s in eligible):
        raise ValueError("批次含仅抓取段合格的试次，请使用 --pick-only 导出")
    dataset_ids = {s["dataset_id"] for s in eligible}
    splits = {s["split"] for s in eligible}
    sources = {s["source"] for s in eligible}
    if len(dataset_ids) != 1 or len(splits) != 1 or len(sources) != 1:
        raise ValueError("同一批次导出的合格试次必须使用同一个 dataset_id、split 与 source")
    dataset_id = next(iter(dataset_ids))
    split = next(iter(splits))
    raw_dataset_id = dataset_id
    make_derived = split in ("train", "val")
    if args.pick_only:
        if not make_derived:
            raise ValueError("--pick-only 仅用于 train/val，其他用途请保留原片")
        missing = [s["trial_id"] for s in eligible if type(s["stages"].get("H")) is not int]
        if missing:
            raise ValueError(f"抓取专项缺少 H 帧，请先 annotate 补标并复核 {', '.join(missing)}")
        _check_pick_sources(out_root, eligible)
    variant = "pick" if args.pick_only else "act"
    clip_end = "H" if args.pick_only else "E"
    derived_dataset_id = f"{dataset_id}_{variant}" if make_derived else None

    chunk_size = args.chunk_size if args.chunk_size is not None else _read_chunk_size(repo)
    if chunk_size <= 0:
        raise ValueError("--chunk-size 必须为正整数")
    raw_root = batch_dir / "dataset_raw"
    der_root = batch_dir / f"dataset_{variant}"
    qc_dir = batch_dir / f"{variant}_qc"
    targets = [
        raw_root,
        batch_dir / "manifest.json",
        batch_dir / "episodes.csv",
        batch_dir / "control.jsonl",
        batch_dir / "alignment.csv",
    ]
    if make_derived:
        targets.extend([der_root, qc_dir])
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        raise ValueError(f"导出目标已存在，请先手动归档或更换 --batch-id：{', '.join(existing)}")

    try:
        import numpy as np  # type: ignore

        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "导出需要 dualarmlab 环境中的 numpy 与 lerobot，请先 conda activate dualarmlab"
        ) from exc

    task = eligible[0]["task"]
    if not task or any(s["task"] != task for s in eligible):
        raise ValueError("同一批次不能混用不同任务描述，请核对试次")
    for session in eligible:
        hashes = session.get("source_sha256")
        if hashes and hashes != _source_hashes(Path(session["video_dir"]), Path(session["motion_log"])):
            raise ValueError(
                f"{session['trial_id']} 复核使用的原片、时间戳或运动日志已变化，请重新导入和复核"
            )
    features = _dataset_features()
    tmp = Path(tempfile.mkdtemp(prefix=".export_tmp_", dir=batch_dir))
    tmp_raw = tmp / "dataset_raw"
    tmp_der = tmp / der_root.name
    raw_ds = LeRobotDataset.create(
        repo_id=raw_dataset_id,
        fps=FPS,
        features=features,
        root=tmp_raw,
        robot_type=ROBOT_TYPE,
        use_videos=True,
        video_backend="pyav",
    )
    der_ds = None
    if make_derived:
        der_ds = LeRobotDataset.create(
            repo_id=derived_dataset_id,
            fps=FPS,
            features=features,
            root=tmp_der,
            robot_type=ROBOT_TYPE,
            use_videos=True,
            video_backend="pyav",
        )

    all_control: list[dict[str, Any]] = []
    all_alignment: list[dict[str, Any]] = []
    manifest_episodes: list[dict[str, Any]] = []
    manifest_clips: list[dict[str, Any]] = []
    frames_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    manifest_episode_meta: list[dict[str, Any]] = []
    derived_global = 0
    derived_ep_idx = 0
    raw_finalized = der_finalized = False
    try:
        for raw_ep_idx, session in enumerate(eligible):
            _validate_meta(session)
            stages = session.get("stages", {})
            if not _stages_complete(stages):
                raise ValueError(f"{session['trial_id']} 阶段帧不全")
            stage_values = [stages[k] for k in _stage_keys(stages)]
            parse_stage_text(",".join(str(v) for v in stage_values), session["total_frames"])
            video_dir = Path(session["video_dir"])
            motion_path = Path(session["motion_log"])
            # 旧试次的人工标注和预览按每窗首帧生成，不静默替换已复核的数据。
            data = compute_episode(video_dir, motion_path, legacy="alignment_mode" not in session)
            rows: list[AlignedRow] = data["rows"]
            if len(rows) != session["total_frames"]:
                raise RuntimeError(
                    f"{session['trial_id']} 源录像/日志已变化：当前对齐 {len(rows)} 帧，登记 {session['total_frames']} 帧"
                )
            qc = qc_episode(data["views"], data["motion"], rows, stages)
            if args.pick_only:
                _check_pick_quality(qc, data, stages)
            errors = _pick_errors(qc)
            if errors:
                raise RuntimeError(f"{session['trial_id']} 重新质检未通过，不能导出。{errors}")
            s_start, s_end = stages["S"], stages[clip_end]
            events = {key: stages[key] for key in _stage_keys(stages)}

            top_reader = VideoFrames(video_dir / "top.mp4")
            wrist_reader = VideoFrames(video_dir / "wrist.mp4")
            try:
                for row in rows:
                    top_img = top_reader.get(row.top_frame)
                    wrist_img = wrist_reader.get(row.wrist_frame)
                    _add_dataset_frame(raw_ds, np, row, top_img, wrist_img, task)
            finally:
                top_reader.close()
                wrist_reader.close()
            # 双摄在采集期并行。离线导出先关闭解码器，逐路编码，避免在多线程进程中 fork。
            raw_ds.save_episode(parallel_encoding=False)

            clip_len = s_end - s_start + 1
            if make_derived:
                top_reader = VideoFrames(video_dir / "top.mp4")
                wrist_reader = VideoFrames(video_dir / "wrist.mp4")
                try:
                    for row in rows[s_start : s_end + 1]:
                        top_img = top_reader.get(row.top_frame)
                        wrist_img = wrist_reader.get(row.wrist_frame)
                        _add_dataset_frame(
                            der_ds, np, row, top_img, wrist_img, PICK_TASK if args.pick_only else task
                        )
                finally:
                    top_reader.close()
                    wrist_reader.close()
                der_ds.save_episode(parallel_encoding=False)

            manifest_episodes.append(
                {
                    "trial_id": session["trial_id"],
                    "batch_id": session["batch_id"],
                    "dataset_id": raw_dataset_id,
                    "episode_index": raw_ep_idx,
                    "source": session["source"],
                    "split": split,
                    "cube": session["cube"],
                    "box": session["box"],
                    "status": "合格",
                    "total_frames": len(rows),
                    **events,
                }
            )
            if make_derived:
                manifest_clips.append(
                    {
                        "dataset_id": derived_dataset_id,
                        "episode_index": derived_ep_idx,
                        "split": split,
                        "source_dataset_id": raw_dataset_id,
                        "source_episode_index": raw_ep_idx,
                        "clip_end": clip_end,
                        "dataset_from_index": derived_global,
                        "dataset_to_index": derived_global + clip_len,
                    }
                )
                for offset in range(clip_len):
                    source_index = s_start + offset
                    frames_rows.append(
                        {
                            "dataset_id": derived_dataset_id,
                            "episode_index": derived_ep_idx,
                            "index": derived_global,
                            "frame_index": offset,
                            "source_dataset_id": raw_dataset_id,
                            "source_episode_index": raw_ep_idx,
                            "top": source_index,
                            "wrist": source_index,
                            "state": source_index,
                            "action": source_index,
                        }
                    )
                    derived_global += 1
                derived_ep_idx += 1

            motion = data["motion"]
            for row in rows:
                if row.control_index is None:
                    continue
                entry = _control_entry(session["trial_id"], row, motion["frames"][row.control_index])
                entry.update(
                    dataset_id=raw_dataset_id,
                    episode_index=raw_ep_idx,
                    in_clip=bool(s_start <= row.frame_index <= s_end),
                )
                all_control.append(entry)
                all_alignment.append(
                    {
                        "trial_id": session["trial_id"],
                        "episode_index": raw_ep_idx,
                        "frame_index": row.frame_index,
                        "t_window_ns": row.t_window_ns,
                        "t_obs_ns": "" if row.t_obs_ns is None else row.t_obs_ns,
                        "control_seq": motion["frames"][row.control_index].get("seq"),
                        "top_frame": "" if row.top_frame is None else row.top_frame,
                        "top_time_ns": "" if row.top_time_ns is None else row.top_time_ns,
                        "wrist_frame": "" if row.wrist_frame is None else row.wrist_frame,
                        "wrist_time_ns": "" if row.wrist_time_ns is None else row.wrist_time_ns,
                        "top_age_ms": _fmt_float(row.top_age_ms),
                        "wrist_age_ms": _fmt_float(row.wrist_age_ms),
                        "skew_ms": _fmt_float(row.skew_ms),
                        "top_repeat": _bool_text(row.top_repeat),
                        "wrist_repeat": _bool_text(row.wrist_repeat),
                        "write_ok": _bool_text(row.write_ok),
                        "control_gap": _bool_text(row.control_gap),
                        "missing_top": _bool_text(row.top_frame is None),
                        "missing_wrist": _bool_text(row.wrist_frame is None),
                        "in_clip": _bool_text(s_start <= row.frame_index <= s_end),
                    }
                )
            manifest_episode_meta.append(
                {
                    "trial_id": session["trial_id"],
                    "episode_index": raw_ep_idx,
                    "total_frames": len(rows),
                    **events,
                    "cube": session["cube"],
                    "box": session["box"],
                    "video_id": session.get("video_id"),
                    "quality_scope": "S-H" if qc.get("pick_only") else "full",
                    "source_sha256": session.get("source_sha256"),
                    "video_dir": session["video_dir"],
                    "motion_log": session["motion_log"],
                }
            )
            episode_rows.append(_episode_csv_row(session, raw_ep_idx))

        raw_ds.finalize()
        raw_finalized = True
        if der_ds is not None:
            der_ds.finalize()
            der_finalized = True

        # 使用与训练和回放相同的元信息检查。
        raw_info = dataset_info(tmp_raw)
        derived_info = dataset_info(tmp_der) if make_derived else None

        tmp_raw.rename(raw_root)
        if make_derived:
            tmp_der.rename(der_root)
    finally:
        if not raw_finalized:
            with contextlib.suppress(Exception):
                raw_ds.finalize()
        if der_ds is not None and not der_finalized:
            with contextlib.suppress(Exception):
                der_ds.finalize()
        shutil.rmtree(tmp, ignore_errors=True)

    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": {
            "name": "DualArmLab 虚实统一接口与数据采集规范",
            "version": PROTOCOL_VERSION,
            "doc": "人工数采协议 v3.0",
        },
        "dataset_id": raw_dataset_id,
        "raw_dataset_id": raw_dataset_id,
        "derived_dataset_id": derived_dataset_id,
        "derived_root": str(der_root) if make_derived else None,
        "clip_end": clip_end if make_derived else None,
        "derived_task": (PICK_TASK if args.pick_only else task) if make_derived else None,
        "task_id": TASK_ID,
        "task": task,
        "source": "real",
        "batch_id": batch_id,
        "split": split,
        "layout": {
            "cube": eligible[0]["cube"],
            "box": eligible[0]["box"],
        },
        "calibration_id": eligible[0].get("calibration_id", "C01"),
        "config_id": eligible[0].get("config_id", "C01"),
        "joint_order": list(AXES),
        "units": UNITS,
        "clock": {
            "source": "time.perf_counter",
            "unit": "ns",
            "alignment": "T[k]=t0+round(k*1e9/30); 按试次对齐模式选完整控制周期，双摄取不晚于 t_obs 的最新帧",
        },
        "software": {
            "python": platform.python_version(),
            "repo_root": str(repo),
            "repo_commit": _git_commit(repo),
        },
        "chunk_size": chunk_size,
        "alignment_modes": {s["trial_id"]: s.get("alignment_mode", "first") for s in eligible},
        "episodes": manifest_episode_meta,
        "skipped_trials": skipped,
        "created_at": _iso(),
    }
    (batch_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    episodes_fields = list(_episode_csv_row(eligible[0]).keys())
    with (batch_dir / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=episodes_fields)
        writer.writeheader()
        for session in sessions:
            status = session.get("status")
            row = _episode_csv_row(session, eligible.index(session) if session in eligible else "")
            row["status"] = status
            writer.writerow(row)

    with (batch_dir / "control.jsonl").open("w", encoding="utf-8") as stream:
        for entry in all_control:
            stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")

    alignment_fields = [
        "trial_id",
        "episode_index",
        *ALIGNMENT_FIELDS,
        "in_clip",
    ]
    with (batch_dir / "alignment.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=alignment_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_alignment)

    if make_derived:
        qc_dir.mkdir(parents=True, exist_ok=True)
        (qc_dir / "manifest.json").write_text(
            json.dumps(
                {"episodes": manifest_episodes, "clips": manifest_clips, "annotations": []},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        with (qc_dir / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(FRAMES_FIELDS))
            writer.writeheader()
            writer.writerows(frames_rows)

    print(f"导出完成  批次 {batch_id}")
    print(
        f"  原始数据集  {raw_dataset_id}  ->  {raw_root}  （{len(eligible)} 集，{sum(e['total_frames'] for e in manifest_episode_meta)} 帧，{raw_info['total_episodes']} episodes）"
    )
    if make_derived:
        print(
            f"  裁剪数据集  {derived_dataset_id}  ->  {der_root}  （{derived_ep_idx} 集，{derived_global} 帧，{derived_info['total_episodes']} episodes）"
        )
        print(f"  ACT 质检   {qc_dir / 'manifest.json'} 与 {qc_dir / 'frames.csv'}")
    else:
        print(f"  用途 {split}：按协议只保留原始数据集，不生成训练裁剪集")
    print(f"  批次清单   {batch_dir / 'manifest.json'}、episodes.csv、control.jsonl、alignment.csv")
    if skipped:
        print(f"  未纳入：{', '.join(skipped)}")

    # 索引质检（仅 train/val 有派生集时适用）
    if make_derived:
        try:
            if TYPE_CHECKING or __package__:
                from . import dataset_check
            else:
                import dataset_check

            report = dataset_check.audit(
                json.loads((qc_dir / "manifest.json").read_text(encoding="utf-8")),
                qc_dir / "frames.csv",
                chunk_size,
                {derived_dataset_id: der_root},
            )
            print(
                f"  索引质检  原片 {report.episodes} 集，训练 {report.clips_by_split['train']} 集，"
                f"验证 {report.clips_by_split['val']} 集，K={chunk_size}，检查 {report.windows} 个动作窗口"
            )
            for warning in report.warnings:
                print(f"  提示  {warning}")
            for issue in report.issues:
                print(f"  ✗ [{issue['code']}] {issue['where']}  {issue['detail']}")
            if report.issues:
                print(
                    f"索引质检未通过，共 {len(report.issues)} 项。数据集已写出但暂不可用于训练，请修复后重导。"
                )
                raise SystemExit(1)
            print("  索引质检通过。")
        except ImportError as exc:
            raise RuntimeError(f"ACT 索引质检缺少依赖，暂不可用于训练。{exc}") from exc
        except SystemExit:
            raise
        except Exception as exc:
            print(f"  ✗ 索引质检失败：{exc}")
            raise SystemExit(1) from exc

    # 回读确认可被仓库入口解析
    check_root = der_root if make_derived else raw_root
    check_id = derived_dataset_id if make_derived else raw_dataset_id
    print(f"  回读测试  so101.py replay --root {check_root} --episode 0")
    result = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/DualArmLab/so101.py"),
            "replay",
            "--root",
            str(check_root),
            "--episode",
            "0",
        ],
        cwd=str(repo),
    )
    if result.returncode != 0:
        print(f"数据集已生成，但回读入口校验失败（{check_id}），请检查环境与数据。")
        raise SystemExit(1)
    print("  导出与回读均通过。")


# ── 子命令实现 ──────────────────────────────────────────────────────────────
def command_check(args: argparse.Namespace) -> None:
    repo = _repo_root()
    config = _read_config(repo)
    print(f"仓库根目录  {repo}")
    print(f"当前提交    {_git_commit(repo)}")
    print(f"任务描述    {config['task']}")
    print(f"试录标识    {config['trial_repo_id']}")
    print(f"配置        {repo / 'configs/DualArmLab/so101.yaml'}")
    print("依赖：")
    missing = []
    for module in ("yaml", "numpy", "av", "cv2", "lerobot", "pyarrow", "datasets"):
        ok = importlib.util.find_spec(module) is not None
        if not ok:
            missing.append(module)
        print(f"  {module:<8} {'可用' if ok else '缺失'}")
    if missing:
        print(f"缺失依赖：{', '.join(missing)}。请先 conda activate dualarmlab 并确认已安装本仓库依赖。")
        raise SystemExit(1)
    if args.skip_repo_check:
        return
    print("调用仓库只读设备检查（不打开串口或相机）：")
    result = subprocess.run(
        [sys.executable, str(repo / "scripts/DualArmLab/so101.py"), "check"],
        cwd=str(repo),
    )
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def _metadata_from_args(args: argparse.Namespace, repo: Path, out_root: Path) -> dict[str, Any]:
    config = _read_config(repo)
    batch_id = args.batch_id
    if not batch_id:
        batch_id = "B" + datetime.now().strftime("%Y%m%d-%H%M%S")
    split = args.split
    trial_id = args.trial_id or _next_trial_id(out_root, split)
    if args.dataset_id:
        dataset_id = args.dataset_id
    elif split == "pilot":
        dataset_id = config["trial_repo_id"]
    else:
        dataset_id = f"local/{TASK_ID}_{split}_{batch_id}"
    meta = {
        "batch_id": batch_id,
        "trial_id": trial_id,
        "dataset_id": _normalize_dataset_id(dataset_id),
        "split": split,
        "cube": args.cube,
        "box": args.box,
        "config_id": args.config_id,
        "calibration_id": args.calibration_id,
        "operator": args.operator or os.environ.get("USER", "operator"),
        "reviewer": args.reviewer or "",
        "notes": args.notes or "",
    }
    _validate_meta(meta)
    return meta


def _print_next_steps(out_root: Path, batch_id: str, trial_id: str, split: str) -> None:
    base = ["python", "scripts/DualArmLab/so101.py", "record"]
    common = ["--output-root", str(out_root), "--batch-id", batch_id]
    print("# 回看并标注阶段帧")
    print(shlex.join([*base, "annotate", *common, "--trial-id", trial_id]))
    print("# 查看批次质检结果")
    print(shlex.join([*base, "report", *common]))
    if split in ("train", "val"):
        print("# 补齐 H 并复核整批后导出抓取专项 S 至 H，与原整段导出二选一")
        print(shlex.join([*base, "export", *common, "--pick-only"]))
        print("# 仅需原整段 S 至 E 时选择此命令")
    else:
        print("# 人工确认合格后导出原始集")
    print(shlex.join([*base, "export", *common]))


def _pick_review(out_root: Path, session: dict[str, Any]) -> None:
    """独立保存建议，保留整条质检及已有标注，不生成训练数据。"""
    if __package__:
        from .grasp_clip import extract
    else:
        from grasp_clip import extract

    batch, trial = session["batch_id"], session["trial_id"]
    folder = _session_dir(out_root, batch, trial) / datetime.now().strftime("pick_%Y%m%d_%H%M%S_%f")
    report = extract(Path(session["video_dir"]), Path(session["motion_log"]), folder, session=session)
    # 重算旧试次时同步相机质检，否则原片预览阶段的 fps_low 仍会阻止人工复核。
    # 报告可能带候选阶段，保留已有人工标注、状态和其他检查结果。
    qc, fresh = session["qc"], report["full_session"]
    for key in ("views", "recording_views"):
        qc["stats"][key] = fresh["stats"][key]
    refreshed = {"fps_low", "frame_gap", "view_coverage"}
    if fresh["stats"]["control"].get("ignored_tail_seq") is not None:
        # 复算确认只多出一个从未发送的尾周期，同步会话及 qc.json 摘要，保留原始日志。
        qc["stats"]["control"] = fresh["stats"]["control"]
        refreshed.update({"incomplete_log", "ignored_tail"})
    for key in ("hard_errors", "warnings"):
        qc[key] = [e for e in qc[key] if e["code"] not in refreshed]
        qc[key].extend(e for e in fresh[key] if e["code"] in refreshed)
    stages = report.get("stages")
    session.pop("pick_review_error", None)
    session["pick_review"] = {
        "folder": str(folder),
        "stages": stages,
        "reasons": report["reasons"],
        "review_notes": report.get("review_notes", []),
        "clip_views": report.get("quality", {}).get("stats", {}).get("views"),
        "status": report["status"],
        "diagnostic": report.get("diagnostic"),
        "review_segment": report.get("review_segment"),
        "return_stop": report.get("return_stop"),
    }
    session["updated_at"] = _iso()
    _save_session(_session_path(out_root, batch, trial), session)
    if stages:
        print("请回看完整取放、七帧拼图与 S–H 预览，核对真实悬停、离桌、抬稳、首次搬运请求和入框。")
        print("确认七帧无误后可使用 annotate --accept-pick，仍须人工标合格。")
        print("复核拼图", _write_stage_preview(out_root, batch, trial, session, stages, folder=folder))


def _after_record(args: argparse.Namespace, out_root: Path, session: dict[str, Any]) -> None:
    if args.no_auto_pick or args.stages or session["split"] not in ("pilot", "train", "val"):
        return
    try:
        _pick_review(out_root, session)
    except (Exception, KeyboardInterrupt) as exc:
        # 采集已停止且原片已登记。保留中断语义和原始保护记录，不自动重试。
        batch, trial = session["batch_id"], session["trial_id"]
        retry = shlex.join([
            sys.executable, str(Path(__file__).with_name("so101.py")), "record", "suggest", "--pick-only",
            "--output-root", str(out_root), "--batch-id", batch, "--trial-id", trial,
        ])
        error = f"{type(exc).__name__} {exc}".rstrip()
        print(f"! {trial} 原片已登记，自动复核未完成。{error}\n离线重试  {retry}", flush=True)
        session["pick_review_error"] = {"reason": error, "retry": retry}
        try:
            _save_session(_session_path(out_root, batch, trial), session)
        except OSError as save_error:
            print(f"! 无法记录复核错误。{save_error}", file=sys.stderr)
        if isinstance(exc, KeyboardInterrupt):
            raise


def _pending_pick(session: dict[str, Any]) -> dict[str, int] | None:
    if session["status"] in ("合格", "留档") or any(v is not None for v in session["stages"].values()):
        return None
    return session.get("pick_review", {}).get("stages")


def command_ingest(args: argparse.Namespace) -> None:
    repo = _repo_root()
    out_root = _resolve_out(args.output_root)
    video_dir = Path(args.video_dir).expanduser()
    meta = _metadata_from_args(args, repo, out_root)
    motion = Path(args.motion_log).expanduser() if args.motion_log else None
    session = ingest_episode(repo, out_root, video_dir, motion, meta, args.stages, force=args.force)
    _after_record(args, out_root, session)
    _print_next_steps(out_root, meta["batch_id"], session["trial_id"], meta["split"])


def run_video_teleop() -> Path:
    """保留原有终端确认和 Ctrl+C 收尾，直接取得本次录像目录。"""
    if TYPE_CHECKING or __package__:
        from . import so101
    else:
        import so101

    folder = so101.main(["video", "--teleop"])
    if folder is None:
        raise RuntimeError("遥操未启动或采集已中止，不写入试次")
    return folder


def command_collect(args: argparse.Namespace) -> None:
    if TYPE_CHECKING or __package__:
        from .record_video import GuardStop
    else:
        from record_video import GuardStop

    repo = _repo_root()
    out_root = _resolve_out(args.output_root)
    if args.episodes < 1:
        raise ValueError("--episodes 必须为正整数")
    if args.episodes > 1 and args.trial_id:
        raise ValueError("--episodes > 1 时不要指定 --trial-id，脚本会自动续号；单条重录请单独运行")
    if args.episodes > 1 and args.stages:
        raise ValueError("--stages 只能用于单条采集；多条请录完后用 annotate 标注")
    fixed_meta = _metadata_from_args(args, repo, out_root)
    batch_id = fixed_meta["batch_id"]
    split = fixed_meta["split"]
    print(
        f"采集 {batch_id} {split} {fixed_meta['cube']}/{fixed_meta['box']} 共 {args.episodes} 条"
        "（终端输入 y 启动遥操，Ctrl+C 停止并确认卸力）",
        flush=True,
    )
    for current in range(args.episodes):
        meta = dict(fixed_meta)
        if current:
            meta["trial_id"] = _next_trial_id(out_root, split)
            _validate_meta(meta)
        _new_trial_path(out_root, meta, args.force)
        motion_log = None
        guard_reason = None
        try:
            video_dir = run_video_teleop()
        except GuardStop as exc:
            if TYPE_CHECKING or __package__:
                from .grasp_clip import return_stop_frame
            else:
                from grasp_clip import return_stop_frame

            # 只登记确实属于本轮的完整原片。失败周期和原始保护原因均保留在整条质检中。
            video_dir = exc.folder
            motion_log = find_motion_log(video_dir)
            motion = load_motion_log(motion_log, video_id=video_dir.name)
            if motion["stop_reason"] != exc.reason or return_stop_frame(motion) is None:
                raise
            guard_reason = exc.reason
            print("J2 保护停机，已确认卸力和双摄收尾，正在离线登记。", flush=True)
        stages = args.stages if current == 0 else None
        try:
            session = ingest_episode(repo, out_root, video_dir, motion_log, meta, stages, force=args.force)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"本次未写入（{video_dir}）：{exc}") from exc
        _after_record(args, out_root, session)
        if guard_reason:
            print(f"保护停机，{guard_reason}。{session['trial_id']} 原片已登记待复核，采集已停止。", flush=True)
            raise SystemExit(1)
        if current == args.episodes - 1:
            _print_next_steps(out_root, batch_id, session["trial_id"], split)


def _suggest_stages_from_log(
    rows: list[dict[str, Any]], total_frames: int
) -> tuple[dict[str, int], list[str]]:
    """根据 control.jsonl 的夹爪开合与关节运动给出 S/G/L/B/R/E 候选。"""
    notes: list[str] = []
    n = len(rows)
    if n != total_frames:
        raise ValueError(f"control.jsonl 帧数 {n} 与总帧数 {total_frames} 不一致")
    j6 = [float(r["state"][5]) for r in rows]
    speed = [0.0] * n
    for i in range(1, n):
        speed[i] = max(abs(float(rows[i]["state"][j]) - float(rows[i - 1]["state"][j])) for j in range(5))

    # 1) 找夹爪开合事件（用从臂 state[5]，0% 闭合 / 100% 全开）
    events: list[dict[str, Any]] = []
    eps = 0.05
    k = 0
    while k < n - 1:
        d = j6[k + 1] - j6[k]
        if abs(d) <= eps:
            k += 1
            continue
        sign = 1 if d > 0 else -1
        start_k = last_k = k
        total = d
        gaps = 0
        j = k + 1
        while j < n - 1:
            dj = j6[j + 1] - j6[j]
            if sign * dj > eps:
                total += dj
                last_k = j
                gaps = 0
            elif abs(dj) <= eps:
                gaps += 1
                if gaps > 2:
                    break
            else:
                break
            j += 1
        if abs(total) >= 3.0 and last_k > start_k:
            events.append(
                {
                    "dir": "open" if sign > 0 else "close",
                    "start": start_k + 1,
                    "end": last_k + 1,
                    "delta": total,
                }
            )
        k = last_k + 1
    closes = [e for e in events if e["dir"] == "close"]
    opens = [e for e in events if e["dir"] == "open"]
    if not closes:
        raise ValueError("运动日志中未检测到夹爪闭爪动作，请人工标注或用 --frames")

    pairs: list[tuple[int, int, float]] = []
    for ci, close in enumerate(closes):
        after = [o for o in opens if o["start"] > close["end"]]
        if not after:
            continue
        op = min(after, key=lambda o: o["start"])
        gap = op["start"] - close["end"]
        if gap > 900:
            continue
        motion = max(
            (
                abs(float(rows[t]["state"][j]) - float(rows[close["end"]]["state"][j]))
                for t in range(close["end"], op["start"] + 1)
                for j in range(5)
            ),
            default=0.0,
        )
        if motion >= 5.0:
            pairs.append((ci, events.index(op), motion))
    if not pairs:
        raise ValueError("未检测到完整的「闭爪 → 搬运 → 松爪」过程（或闭爪后没有松爪），请人工标注")
    pairs.sort(key=lambda p: (-p[2], p[0]))
    if len(pairs) > 1:
        notes.append(f"检测到 {len(pairs)} 组可能的抓放，已选搬运幅度最大的一组，请核对是否录了多轮动作")
    close = closes[pairs[0][0]]
    op = events[pairs[0][1]]
    grasp_idx = close["start"]
    release_idx = op["start"]

    def sustained(lo: int, hi: int, thr: float = 0.12, persist: int = 2) -> int | None:
        for i in range(max(1, lo), min(hi, n - 1) + 1):
            if all(speed[min(i + q, n - 1)] > thr for q in range(persist)):
                return i
        return None

    # 2) S：闭爪前的预抓取稳定段最后一帧；若闭爪前仍在移动，取最后一段接近运动的起点前一帧
    p = None
    for t in range(grasp_idx - 1, max(0, grasp_idx - 90) - 1, -1):
        if speed[t] > 0.15:
            p = t
            break
    if p is None or (grasp_idx - 1 - p) >= 3:
        start_idx = max(0, grasp_idx - 1)
    else:
        m = p
        while m > 0 and (speed[m] > 0.08 or any(speed[max(0, m - q)] > 0.08 for q in range(1, 4))):
            m -= 1
        start_idx = max(0, max(m, grasp_idx - 90) - 1)
    if start_idx >= grasp_idx:
        start_idx = max(0, grasp_idx - 1)

    # 3) L：闭爪结束后第一次持续关节运动（起吊/搬运开始）
    lift_idx = sustained(close["end"] + 1, release_idx - 1, thr=0.12, persist=2)
    if lift_idx is None or lift_idx >= release_idx:
        if release_idx - grasp_idx < 4:
            raise ValueError("闭爪与松爪间隔过短，无法推断 L/B，请人工标注")
        lift_idx = grasp_idx + max(1, (release_idx - grasp_idx) // 4)
        notes.append("闭爪后未检测到明显起吊运动，L 为按时间估算的候选值")

    # 4) B：松爪前最后一段搬运运动结束后的第一帧（到达释放位）
    q = None
    for t in range(release_idx - 1, lift_idx, -1):
        if speed[t] > 0.12:
            q = t
            break
    box_idx = q + 1 if q is not None and (release_idx - 1 - q) >= 2 else max(lift_idx + 1, release_idx - 1)
    if box_idx <= lift_idx:
        box_idx = min(release_idx - 1, lift_idx + 1)
    if box_idx <= lift_idx or box_idx >= release_idx:
        raise ValueError("无法推断夹爪位于白框上方的 B 帧，请人工标注")

    # 5) E：松爪后第一次持续撤离运动结束、到达撤离线附近的第一帧
    start_after = op["end"] + 1
    e_onset = sustained(start_after, min(n - 1, release_idx + 120), thr=0.12, persist=2)
    if e_onset is not None:
        end_idx = e_onset
        while end_idx + 1 < n and speed[end_idx + 1] > 0.08:
            end_idx += 1
        while end_idx > release_idx and speed[end_idx] <= 0.08:
            end_idx -= 1
    else:
        end_idx = min(n - 2, release_idx + 15)
        notes.append("松爪后未检测到明显撤离运动，E 为按时间估算的候选值")
    if end_idx <= release_idx:
        end_idx = min(n - 1, release_idx + 1)
    if end_idx >= n:
        raise ValueError("试次末尾没有可用的 E 帧，请重新采集或人工标注")
    if n - 1 - end_idx < FPS:
        notes.append(f"E 后仅剩 {n - 1 - end_idx} 帧，不足约 1 秒观察时间，建议重录或调整 E")

    stages = {"S": start_idx, "G": grasp_idx, "L": lift_idx, "B": box_idx, "R": release_idx, "E": end_idx}
    parse_stage_text(",".join(str(stages[key]) for key in STAGE_KEYS), total_frames)
    return stages, notes


def _write_stage_preview(
    out_root: Path,
    batch_id: str,
    trial_id: str,
    session: dict[str, Any],
    stages: dict[str, int],
    *,
    folder: Path | None = None,
) -> Path:
    """把六或七个候选阶段帧拼成一张大图，方便快速人工核对。"""
    import cv2  # type: ignore

    video_dir = Path(session["video_dir"])
    rows = _load_alignment_objs(_session_dir(out_root, batch_id, trial_id) / "alignment.csv")
    caps = {view: _ReviewVideo(video_dir / f"{view}.mp4") for view in VIEWS}
    labels = {"S": "start", "G": "close", "L": "lift", "B": "above box", "R": "release", "E": "withdraw"}
    labels["H"] = "handoff"
    keys = _stage_keys(stages)
    cell_w, cell_h = 320, 240
    head_h = 34
    label_w = 190
    canvas_w = label_w + cell_w * 2
    import numpy as np  # type: ignore

    canvas = np.zeros(((head_h + cell_h) * len(keys), canvas_w, 3), dtype=np.uint8)
    try:
        for idx, key in enumerate(keys):
            fi = stages[key]
            row = rows[fi]
            y0 = idx * (head_h + cell_h)
            cv2.rectangle(canvas, (0, y0), (canvas_w, y0 + head_h), (35, 35, 35), -1)
            text = f"{key} {fi}  {labels[key]}"
            cv2.putText(
                canvas, text, (8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 120), 2, cv2.LINE_AA
            )
            for pos, (view, frame_attr) in enumerate((("top", "top_frame"), ("wrist", "wrist_frame"))):
                frame_no = getattr(row, frame_attr)
                if frame_no is None:
                    continue
                image = caps[view].get_bgr(int(frame_no))
                image = cv2.resize(image, (cell_w, cell_h))
                cv2.putText(
                    image,
                    view,
                    (6, cell_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                canvas[
                    y0 + head_h : y0 + head_h + cell_h, label_w + pos * cell_w : label_w + (pos + 1) * cell_w
                ] = image
    finally:
        for cap in caps.values():
            cap.close()
    out_path = (folder or _session_dir(out_root, batch_id, trial_id)) / "stage_preview.jpg"
    if not cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f"无法保存拼图 {out_path}")
    return out_path


def command_suggest(args: argparse.Namespace) -> None:
    out_root = _resolve_out(args.output_root)
    path = _session_path(out_root, args.batch_id, args.trial_id)
    if not path.is_file():
        raise ValueError(f"找不到试次记录 {path}")
    session = json.loads(path.read_text(encoding="utf-8"))
    if args.pick_only or ("pick_review" in session and not args.six_only):
        if args.apply:
            raise ValueError("专项建议只供复核，请核对原片后用 annotate --accept-pick")
        _pick_review(out_root, session)
        return
    control_path = _session_dir(out_root, args.batch_id, args.trial_id) / "control.jsonl"
    if not control_path.is_file():
        raise ValueError(f"找不到控制记录 {control_path}")
    control = [
        json.loads(line) for line in control_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    control.sort(key=lambda row: int(row["frame_index"]))
    stages, notes = _suggest_stages_from_log(control, int(session["total_frames"]))
    existing = {key: session.get("stages", {}).get(key) for key in STAGE_KEYS}
    print(f"试次 {args.trial_id} 运动日志推断阶段帧（仅为候选，须人工核对）")
    for key in STAGE_KEYS:
        old = existing.get(key)
        diff = "" if old is None else (f"（当前标注 {old}）" if old != stages[key] else "（与当前标注一致）")
        print(f"  {key} = {stages[key]:<5d}{diff}")
    if _stages_complete(existing) and any(existing[key] != stages[key] for key in STAGE_KEYS):
        print("提示：当前已标注与运动日志推断存在差异，请先看复核拼图再决定是否覆盖。")
    for note in notes:
        print(f"  ! {note}")
    video_dir = Path(session["video_dir"])
    if video_dir.is_dir():
        try:
            preview = _write_stage_preview(out_root, args.batch_id, args.trial_id, session, stages)
            print(f"复核拼图  {preview}")
        except Exception as exc:
            print(f"! 复核拼图生成失败（不影响候选帧）：{exc}")
    if not args.apply:
        print("# 确认候选无误后写入，状态为待复核")
        print(
            shlex.join(
                [
                    "python",
                    "scripts/DualArmLab/so101.py",
                    "record",
                    "suggest",
                    "--output-root",
                    str(out_root),
                    "--batch-id",
                    args.batch_id,
                    "--trial-id",
                    args.trial_id,
                    "--six-only",
                    "--apply",
                ]
            )
        )
    if args.apply:
        if session.get("stages", {}).get("H") is not None:
            raise ValueError("已标注 H，请在 annotate 中复核七个阶段，避免候选覆盖人工交接点")
        result = _apply_stages(out_root, args.batch_id, args.trial_id, stages)
        print(
            f"已写入候选阶段帧，当前状态：{result['status']}；确认方块入框且无干预/碰撞后再执行 --mark 合格。"
        )


def command_annotate(args: argparse.Namespace) -> None:
    out_root = _resolve_out(args.output_root)
    path = _session_path(out_root, args.batch_id, args.trial_id)
    if not path.is_file():
        raise ValueError(f"找不到试次记录 {path}")
    session = json.loads(path.read_text(encoding="utf-8"))
    stages: dict[str, int] | None = None
    if args.accept_pick:
        stages = _pending_pick(session)
        if not stages or set(stages) != set(PICK_STAGE_KEYS):
            raise ValueError("没有可确认的七帧候选，或已有人工标注，请使用 annotate 复核")
        if _source_hashes(Path(session["video_dir"]), Path(session["motion_log"])) != session["source_sha256"]:
            raise ValueError("原片或日志已变化，请重新登记")
    elif args.frames:
        stages = parse_stage_text(args.frames, session["total_frames"])
    elif args.h_frame is not None:
        if not _stages_complete(session["stages"]):
            raise ValueError("补 H 前请先标全 S,G,L,B,R,E，或用 --frames 一次给出七帧")
        stages = {**session["stages"], "H": args.h_frame}
    elif args.mark == "合格" and not _stages_complete(session["stages"]):
        raise ValueError("请先复核并标注阶段帧，明确采纳候选时加 --accept-pick")
    elif args.mark and _stages_complete(session.get("stages", {})):
        # 已标全阶段帧、仅改状态时不再弹标注窗口。
        stages = session["stages"].copy()
    else:
        video_dir = Path(session["video_dir"])
        if not video_dir.is_dir():
            raise ValueError(f"录像目录不存在：{video_dir}")
        rows = _load_alignment_objs(_session_dir(out_root, args.batch_id, args.trial_id) / "alignment.csv")
        if candidate := _pending_pick(session):
            print("已预填七个候选帧，请核对并调整，保存后才写入正式标注。")
            session = dict(session, stages=candidate)
        stages = _annotate_interactive(session, video_dir, rows)
        if stages is None:
            return
    result = _apply_stages(out_root, args.batch_id, args.trial_id, stages, mark=args.mark)
    if result["status"] == "合格" and result["qc"].get("pick_only"):
        print("已人工确认抓取段。完整取放未通过，只有 train/val 可用 export --pick-only 导出抓取段。")
    elif result["status"] == "合格":
        print(f"已人工确认合格，可以继续采集，或运行 export 导出批次 {args.batch_id}。")
    elif result["status"] == "待复核":
        if _pick_errors(result["qc"]):
            print("存在硬性问题，暂不能标为合格；请用 report 查看。")
        else:
            print(
                f"阶段帧已保存。请人工确认方块入框且全程无干预/碰撞，确认后运行 annotate "
                f"--batch-id {args.batch_id} --trial-id {args.trial_id} --mark 合格。"
            )


def command_report(args: argparse.Namespace) -> None:
    out_root = _resolve_out(args.output_root)
    sessions_dir = out_root / args.batch_id / "sessions"
    paths = sorted(sessions_dir.glob("*.json")) if sessions_dir.is_dir() else []
    if not paths:
        raise ValueError(f"批次 {args.batch_id} 没有试次记录：{sessions_dir}")
    sessions = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if args.json:
        print(json.dumps(sessions, ensure_ascii=False, indent=2))
        return
    print(f"批次 {args.batch_id}  共 {len(sessions)} 条")
    print(
        f"{'试次':<8}{'用途':<11}{'布局':<8}{'状态':<8}{'帧数':>6}"
        f"{'主摄':>7}{'腕摄':>7}{'控制':>7}{'空窗':>5}{'写败':>5}"
        f"{'年龄max':>9}{'时差max':>9}  阶段 S/G/L/H/B/R/E"
    )
    for s in sessions:
        views = s["qc"]["stats"]["views"]
        align = s["qc"]["stats"]["alignment"]
        control = s["qc"]["stats"]["control"]
        stages = s.get("stages", {})
        stage_text = "/".join("-" if stages.get(k) is None else str(stages[k]) for k in PICK_STAGE_KEYS)
        print(
            f"{s['trial_id']:<8}{s.get('split', ''):<11}{s.get('cube', '') + '/' + s.get('box', ''):<8}"
            f"{s.get('status', ''):<8}{s.get('total_frames', 0):>6}"
            f"{views['top']['fps']:>7.2f}{views['wrist']['fps']:>7.2f}{control['hz']:>7.1f}"
            f"{align.get('gap_windows', 0):>5}{align.get('write_failed_windows', 0):>5}"
            f"{str(align.get('max_age_ms')):>9}{str(align.get('max_skew_ms')):>9}  {stage_text}"
        )
        if s["qc"].get("pick_only"):
            print("  仅 S–H 通过质检，完整取放未通过")
        for issue in s["qc"].get("pick", {}).get("hard_errors", []):
            print("  S–H 未通过", issue["detail"])
        if error := s.get("pick_review_error"):
            print("  自动复核未完成", error["reason"])
            print("  离线重试", error["retry"])
        if review := s.get("pick_review"):
            print("  自动建议", review["stages"] or "，".join(review["reasons"]), review["folder"])
            if clip_views := review.get("clip_views"):
                print(f"  S–H 实测 主摄 {clip_views['top']['fps']:.2f} 腕摄 {clip_views['wrist']['fps']:.2f} FPS")
            if segment := review.get("review_segment"):
                print("  独立复核片段", segment["start"], "至", segment["end"], segment["video"])
    problems = [s for s in sessions if s["qc"].get("hard_errors") or s["qc"].get("warnings")]
    if problems:
        print("")
        for s in problems:
            print(f"{s['trial_id']}（{s['status']}）")
            for issue in s["qc"].get("hard_errors", []):
                print(f"  ✗ [{issue['code']}] {issue['detail']}")
            for issue in s["qc"].get("warnings", []):
                print(f"  ! [{issue['code']}] {issue['detail']}")


def command_grasp(args: argparse.Namespace) -> None:
    if __package__:
        from .grasp_clip import extract
    else:
        from grasp_clip import extract

    video = args.video_dir.expanduser().resolve()
    log = args.motion_log.expanduser().resolve() if args.motion_log else find_motion_log(video)
    extract(video, log, args.output.expanduser().resolve())


def add_commands(parser: argparse.ArgumentParser) -> None:
    """独立入口和 so101.py record 共用一套参数。"""
    sub = parser.add_subparsers(dest="record_action", required=True)

    check = sub.add_parser("check", help="查看配置、依赖与设备路径，不打开设备")
    check.add_argument("--skip-repo-check", action="store_true", help="不调用仓库的 so101.py check")

    def add_record_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--output-root", default=str(Path.home() / "dualarmlab-data"), help="本地数据根目录")
        p.add_argument("--batch-id", type=_identifier, help="批次号；缺省按时间生成")
        p.add_argument("--trial-id", type=_identifier, help="试次编号；缺省按用途自动续号（PIL01/T01/...）")
        p.add_argument("--split", choices=tuple(SPLIT_PREFIX), default="pilot", help="用途，默认 pilot 试录")
        p.add_argument("--dataset-id", help="数据集 ID；缺省按用途/批次生成")
        p.add_argument("--cube", choices=CUBE_CHOICES, required=True, help="方块区 P1–P5")
        p.add_argument("--box", choices=BOX_CHOICES, required=True, help="框位 B1–B3")
        p.add_argument("--config-id", default="C01", help="配置号，默认 C01")
        p.add_argument("--calibration-id", default="C01", help="标定版本号，默认 C01")
        p.add_argument("--operator", help="示教员/操作员，缺省取系统用户")
        p.add_argument("--reviewer", default="", help="复核人")
        p.add_argument("--notes", default="", help="备注")
        p.add_argument("--stages", help="阶段帧 S,G,L,[H],B,R,E，录后已知时可一次给出")
        p.add_argument("--no-auto-pick", action="store_true", help="只登记原片，跳过默认的单块 S–H 自动复核")
        p.add_argument("--force", action="store_true", help="允许覆盖已存在的同编号试次记录")

    collect = sub.add_parser("collect", help="引导录制一条遥操数据并保存对齐记录")
    add_record_args(collect)
    collect.add_argument("--episodes", type=int, default=1, help="连续采集条数，默认 1")

    ingest = sub.add_parser("ingest", help="对已有 video --teleop 目录离线整理与质检")
    add_record_args(ingest)
    ingest.add_argument("--video-dir", required=True, help="video --teleop 生成的录像目录")
    ingest.add_argument("--motion-log", help="同次遥操 JSONL。旧录像没有 video_id 时需显式指定")

    grasp = sub.add_parser("grasp", help="离线截取黑块 S–H，输出待复核的双摄预览与诊断，不导出训练集")
    grasp.add_argument("--video-dir", type=Path, required=True, help="原始双摄录像目录")
    grasp.add_argument("--motion-log", type=Path, help="同次遥操 JSONL，默认按 video_id 匹配")
    grasp.add_argument("--output", type=Path, required=True, help="尚不存在的新目录")

    annotate = sub.add_parser("annotate", help="标注或修改阶段帧 S/G/L/[H]/B/R/E")
    annotate.add_argument("--output-root", default=str(Path.home() / "dualarmlab-data"))
    annotate.add_argument("--batch-id", type=_identifier, required=True)
    annotate.add_argument("--trial-id", type=_identifier, required=True)
    points = annotate.add_mutually_exclusive_group()
    points.add_argument("--accept-pick", action="store_true", help="人工核对后采纳七个候选帧，不覆盖已有标注")
    points.add_argument("--frames", help="指定 S,G,L,H,B,R,E 或原六阶段 S,G,L,B,R,E，跳过交互窗口")
    points.add_argument("--h-frame", type=int, help="给已标注的试次补 H，填抬稳后开始搬运前的最后一帧")
    annotate.add_argument(
        "--mark",
        choices=("合格", "待复核", "留档"),
        help="人工状态：只有看回放确认方块入框且无干预/碰撞后才用 合格；其余用 待复核/留档",
    )

    report = sub.add_parser("report", help="查看批次试次与质检结果")
    report.add_argument("--output-root", default=str(Path.home() / "dualarmlab-data"))
    report.add_argument("--batch-id", type=_identifier, required=True)
    report.add_argument("--json", action="store_true", help="输出 JSON")

    suggest = sub.add_parser("suggest", help="根据运动日志推断阶段帧候选并生成复核拼图（不自动判合格）")
    suggest.add_argument("--output-root", default=str(Path.home() / "dualarmlab-data"))
    suggest.add_argument("--batch-id", type=_identifier, required=True)
    suggest.add_argument("--trial-id", type=_identifier, required=True)
    mode = suggest.add_mutually_exclusive_group()
    mode.add_argument("--six-only", action="store_true", help="按旧版六帧流程复核完整抓放，不推断 H")
    mode.add_argument("--pick-only", action="store_true", help="复算单块七帧及 S–H 预览，保留人工标注")
    suggest.add_argument("--apply", action="store_true", help="把候选阶段帧写入试次（状态为待复核）")

    export = sub.add_parser("export", help="导出合格试次为 LeRobotDataset v3")
    export.add_argument("--output-root", default=str(Path.home() / "dualarmlab-data"))
    export.add_argument("--batch-id", type=_identifier, required=True)
    export.add_argument("--chunk-size", type=int, help="ACT 动作窗口长度，缺省读 train_act.yaml")
    export.add_argument(
        "--pick-only", action="store_true", help="抓取专项，保留原片并将 train/val 裁为 S 至 H（含 H）"
    )


def run(args: argparse.Namespace) -> None:
    commands = {
        "check": command_check,
        "collect": command_collect,
        "ingest": command_ingest,
        "grasp": command_grasp,
        "annotate": command_annotate,
        "report": command_report,
        "suggest": command_suggest,
        "export": command_export,
    }
    try:
        commands[args.record_action](args)
    except KeyboardInterrupt:
        print("\n操作已中止。若遥操已启动，请确认终端显示从臂六轴已卸力。")
        raise SystemExit(130) from None
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"{args.record_action} 已停止。{exc}") from exc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="manual_collect.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_commands(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
