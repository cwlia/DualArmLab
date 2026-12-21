# 用途  从臂只读正运动学、运动日志复算和固定点探针/TCP 标定。
# 环境  在仓库根目录执行 conda activate dualarmlab，需 LeRobot 的 kinematics 依赖。
# 入口  通过 so101.py pose 或 calibrate-tcp 调用。外部程序可复用 FollowerFK.compute。
# 帮助  python scripts/DualArmLab/so101.py pose --help
# 示例  python scripts/DualArmLab/so101.py pose --state 10 -15 20 45 30 50 --json
# 说明  不给运动指令。无 --state/--motion-log 的 pose 和显式 --collect 才读从臂，不打开相机。
"""从臂 J1–J5 决定刚性工具位姿。J6 为实际开度，只在应用偏移时核对。"""

import argparse
import hashlib
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from lerobot.utils.import_utils import _placo_available, require_package

if TYPE_CHECKING or _placo_available:
    from lerobot.model.kinematics import RobotKinematics

if TYPE_CHECKING or __package__:
    from .geometry import BASE, MAX_STATIC_SPREAD_DEG, TOOL, VERSION, fit_pivot, numbers, read_yaml, transform
    from .interface import CONFIG_DIR
    from .joints import JOINTS, joint_label
else:
    from geometry import BASE, MAX_STATIC_SPREAD_DEG, TOOL, VERSION, fit_pivot, numbers, read_yaml, transform
    from interface import CONFIG_DIR
    from joints import JOINTS, joint_label

MODEL = CONFIG_DIR / "so101_follower_fk.urdf"
ARM_JOINTS = tuple(JOINTS)[:5]
IDENTITY = ("source", "arm_id", "servo_calibration_sha256", "model_sha256")
Row = dict[str, Any]


class UnstableSampleError(ValueError):
    """仅可重采的姿态问题。硬件或通信错误必须向外抛出并关闭设备。"""


def read_window(sample: Callable[[], Row], duration_ms: int = 120) -> list[Row]:
    """测量一小段静止窗口，按实际反馈时间采样，不假设固定控制频率。"""
    rows = [sample()]
    deadline = time.perf_counter() + 1
    while rows[-1]["t_state_ns"] - rows[0]["t_state_ns"] < duration_ms * 1_000_000:
        time.sleep(0.005)
        row = sample()
        if row["t_state_ns"] <= rows[-1]["t_state_ns"] or time.perf_counter() > deadline:
            raise RuntimeError("从臂采样超时或时钟未递增")
        rows.append(row)
    return rows


def check_still(rows: list[Row], *, check_model: bool = True) -> list[float]:
    """用全窗口检查运动和越界，不平均角度或裁剪原读数。"""
    if len(rows) < 3:
        raise UnstableSampleError("窗口内从臂读数不足 3 次")
    outside = sorted({joint for row in rows for joint in row["outside_model"]})
    if check_model and outside:
        raise UnstableSampleError(f"{', '.join(outside)} 超出模型范围")
    spread = np.ptp([r["state"][:5] for r in rows], axis=0)
    if spread.max() > MAX_STATIC_SPREAD_DEG:
        raise UnstableSampleError(f"J{spread.argmax() + 1} 变化 {spread.max():.3f}°，请保持静止")
    return spread.tolist()


def model_limits(raw: bytes) -> dict[str, np.ndarray]:
    """读取锁定的几何模型，限位只用于判定模型适用范围。"""
    root = ET.fromstring(raw)
    limits = {}
    for name in ARM_JOINTS:
        limit = root.find(f"joint[@name='{name}']/limit")
        if limit is None:
            raise ValueError(f"模型缺少 {name} 限位")
        limits[name] = np.rad2deg([float(limit.attrib[k]) for k in ("lower", "upper")])
    return limits


class FollowerFK:
    """一个实例复用一条 Placo 链。单线程使用，不连接设备。"""

    def __init__(self) -> None:
        raw = MODEL.read_bytes()
        self.model_sha256 = hashlib.sha256(raw).hexdigest()
        self.limits = model_limits(raw)
        try:
            require_package("placo", extra="kinematics")
            self.model = RobotKinematics(str(MODEL), target_frame_name=TOOL, joint_names=list(ARM_JOINTS))
        except ImportError as exc:
            raise RuntimeError(f"请检查 LeRobot kinematics 依赖和 Placo 版本。{exc}") from exc

    def compute(
        self,
        state: object,
        *,
        t_state_ns: int | None = None,
        source: str = "state",
        arm_id: str | None = None,
        servo_calibration_sha256: str | None = None,
    ) -> Row:
        """输出 JSON 可序列化的位姿。state 顺序与 observation.state 相同，角度直接传入 LeRobot。"""
        q = numbers(state, (6,), "从臂状态 J1–J6")
        if np.any(np.abs(q[:5]) > 180) or not 0 <= q[5] <= 100:
            raise ValueError("请使用 J1–J5 单圈角度（度）和 J6 开度 0–100%，勿传原始刻度")
        if t_state_ns is not None and (type(t_state_ns) is not int or t_state_ns < 0):
            raise ValueError("t_state_ns 必须是非负整数或 null")
        outside = [
            joint_label(name)
            for name, angle in zip(ARM_JOINTS, q[:5], strict=True)
            if not self.limits[name][0] <= angle <= self.limits[name][1]
        ]
        world_tool = self.model.forward_kinematics(q[:5])
        world_base = self.model.robot.get_T_world_frame(BASE)
        base_tool = transform(np.linalg.inv(world_base) @ world_tool, "T_base_tool")
        return {
            "version": VERSION,
            "source": source,
            "arm_id": arm_id,
            "servo_calibration_sha256": servo_calibration_sha256,
            "model_sha256": self.model_sha256,
            "base_frame": BASE,
            "tool_frame": TOOL,
            "length_unit": "m",
            "state": q.tolist(),
            "t_state_ns": t_state_ns,
            "outside_model": outside,
            "T_base_tool": base_tool.tolist(),
            "T_base_probe": None,
            "T_base_tcp": None,
            "tool_offset_id": None,
        }

    def j3_candidate(self, row: Row, offset_deg: float) -> Row:
        """从原始反馈另算候选 FK。两套角度均须合规，绝不改写实测行或复用其 TCP。"""
        offset = float(numbers(offset_deg, (), "J3 候选偏差"))
        if "j3_candidate" in row or row.get("model_sha256") != self.model_sha256:
            raise ValueError("需要相同 URDF 的原始位姿，不能重复补偿")
        state = numbers(row["state"], (6,), "原始反馈")
        original = self.compute(state)
        if not np.allclose(
            transform(row["T_base_tool"], "原始 T_base_tool"), original["T_base_tool"], atol=1e-8, rtol=0
        ):
            raise ValueError("原始反馈与 FK 复算不一致")
        # 已采手眼配对须核对完整静止窗口，不能只看最接近图像的一帧。
        window = np.asarray(row.get("window_state", [state]), dtype=float)
        if window.ndim != 2 or not len(window) or window.shape[1] != 6 or not np.isfinite(window).all():
            raise ValueError("无效的静止窗口")
        low, high = np.array([self.limits[name] for name in ARM_JOINTS]).T
        if (
            row["outside_model"]
            or original["outside_model"]
            or np.any((window[:, :5] < low) | (window[:, :5] > high))
        ):
            raise ValueError("原始反馈超出模型范围")
        state[2] += offset
        j3 = window[:, 2] + offset
        if not low[2] <= state[2] <= high[2] or np.any((j3 < low[2]) | (j3 > high[2])):
            raise ValueError("J3 候选角度超出模型范围")
        return {
            "status": "diagnostic_only",
            "allowed_for_motion": False,
            "j3_offset_deg": offset,
            "model_state": state.tolist(),
            "T_base_tool": self.compute(state)["T_base_tool"],
        }


@contextmanager
def read_follower(fk: FollowerFK, *, manual: bool = False) -> Iterator[Callable[[], Row]]:
    """只打开去掉相机的从臂总线。所有退出路径保持原力矩状态。"""
    if TYPE_CHECKING or __package__:
        from . import devices, teleop_guard
    else:
        import devices
        import teleop_guard

    config = devices.load_config()
    arm = devices.one_arm(config, "follower")
    with devices.open_follower(config) as follower:
        bus = follower.bus
        teleop_guard._check_calibration(bus, "从臂")
        teleop_guard._check_mode(bus, "从臂")
        digest = hashlib.sha256(devices.calibration_path(arm).read_bytes()).hexdigest()

        def check_manual() -> None:
            if manual and any(teleop_guard._read(bus, "Torque_Enable").values()):
                raise ValueError("手动定点采样前应确认从臂已卸力。当前未调整力矩")

        check_manual()

        def sample() -> Row:
            check_manual()
            teleop_guard.read_status(bus, "从臂")
            started = time.perf_counter_ns()
            raw = teleop_guard._position_feedback(bus, follower=True)
            timestamp = time.perf_counter_ns()
            q = teleop_guard._units(bus, raw)
            row = fk.compute(
                [q[name] for name in JOINTS],
                t_state_ns=timestamp,
                source="follower",
                arm_id=arm.device.id,
                servo_calibration_sha256=digest,
            )
            row["t_position_read_start_ns"] = started
            row["follower_raw"] = {joint_label(name): raw[name] for name in JOINTS}
            return row

        yield sample


def _rows(path: Path) -> Iterator[Row]:
    with path.expanduser().open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name} 第 {line_no} 行 JSON 无效") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name} 第 {line_no} 行应是 JSON 对象")
            yield row


def frame_state(frame: Row) -> object:
    """日志只取实测值。兼容旧版 follower 字典和新版 state 向量。"""
    state = frame.get("state")
    if state is None and isinstance(frame.get("follower"), dict):
        return [frame["follower"].get(f"J{i}") for i in range(1, 7)]
    return state


def log_poses(fk: FollowerFK, path: Path, seq: int | None) -> Iterator[Row]:
    """只读新日志的 state 或旧日志的 follower。旧日志没有纳秒时钟时保留空值。"""
    found = False
    for frame in _rows(path):
        if frame.get("event") != "frame" or (seq is not None and frame.get("seq") != seq):
            continue
        index = frame.get("seq")
        status = frame.get("status")
        if status is not None and (
            not isinstance(status, dict) or any(status.get(f"J{i}") != 0 for i in range(1, 7))
        ):
            raise ValueError(f"日志第 {index} 帧从臂状态码异常或不完整")
        state = frame_state(frame)
        if state is None:
            raise ValueError(f"日志第 {index} 帧缺少从臂实测 state 或 follower")
        row = fk.compute(state, t_state_ns=frame.get("t_state_ns"), source="log")
        found = True
        yield {**row, "seq": index, "elapsed_ms": frame.get("elapsed_ms")}
        if seq is not None:
            return
    if not found:
        raise ValueError("运动日志未找到匹配的 frame，请核对 --seq")


def _collect(fk: FollowerFK, opening_tolerance: float) -> list[Row]:
    print("只读从臂，不改变力矩。保持同一固定点和开度，换不同朝向。静止后回车采样，输入 done 结束。")
    rows: list[Row] = []
    with read_follower(fk, manual=True) as sample:
        while True:
            answer = input(f"已采 {len(rows)} 组 > ").strip()
            if answer == "done":
                return rows
            if answer:
                print("回车采样，done 结束，Ctrl+C 取消。")
                continue
            window = read_window(sample)
            try:
                check_still(window)
            except UnstableSampleError as exc:
                print(f"{exc}，请重采本点")
                continue
            row = window[len(window) // 2]
            if any(abs(r["state"][5] - row["state"][5]) > opening_tolerance for r in window):
                print("采样时 J6 开度变化超出容差，请固定探针后重采")
                continue
            rows.append(row)
            print("实测 J1–J6", np.round(row["state"], 3))


def _sample_rows(fk: FollowerFK, path: Path) -> list[Row]:
    samples = []
    for row in _rows(path):
        # 始终从实测状态重算，禁止直接信任外部给出的位姿或把模型样例当成实测。
        if row.get("source") == "synthetic":
            samples.append(fk.compute(row.get("state"), source="synthetic"))
            continue
        if (
            row.get("version") != VERSION
            or row.get("model_sha256") != fk.model_sha256
            or row.get("source") not in ("state", "follower")
        ):
            raise ValueError("请提供同一版本模型的 pose --json 固定点采样")
        if row["source"] == "follower" and not all(
            row.get(k) for k in ("arm_id", "servo_calibration_sha256", "t_state_ns")
        ):
            raise ValueError("从臂实测样本缺少身份、校准版本或时钟")
        samples.append(
            fk.compute(
                row.get("state"),
                t_state_ns=row.get("t_state_ns"),
                source=row["source"],
                arm_id=row.get("arm_id"),
                servo_calibration_sha256=row.get("servo_calibration_sha256"),
            )
        )
    return samples


def _offset_id(data: Row) -> str:
    encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def calibrate_tool(rows: list[Row], kind: str, tolerance: float) -> Row:
    """求固定点偏移，保留实测状态、标定开度、模型和舵机校准指纹以供复查。"""
    if not rows or kind not in ("probe", "tcp") or not 0 <= tolerance < 100:
        raise ValueError("需要固定点采样、有效的偏移类型和 [0,100) 的开度容差")
    identity = {key: rows[0][key] for key in IDENTITY}
    if any(row[key] != value for row in rows for key, value in identity.items()):
        raise ValueError("不能混用不同来源、从臂、舵机校准或模型的采样")
    if any(row["outside_model"] for row in rows):
        raise ValueError("固定点采样存在超出模型范围的关节")
    openings = np.array([row["state"][5] for row in rows])
    opening = float(np.median(openings))
    if np.max(np.abs(openings - opening)) > tolerance:
        raise ValueError("固定点采样的 J6 开度变化超出容差")
    offset, pivot, fit = fit_pivot([row["T_base_tool"] for row in rows])
    result = {
        "version": VERSION,
        **identity,
        "length_unit": "m",
        "tool_frame": TOOL,
        "base_frame": BASE,
        "kind": kind,
        f"T_tool_{kind}": offset.tolist(),
        "opening_percent": opening,
        "opening_tolerance": tolerance,
        "pivot_base_m": pivot.tolist(),
        "fit": fit,
        "samples": [{"state": r["state"], "t_state_ns": r["t_state_ns"]} for r in rows],
    }
    result["tool_offset_id"] = _offset_id(result)
    return result


def apply_offset(row: Row, calibration: Row) -> Row:
    """局部偏移跟随手腕旋转。无适用标定时不声称获得实际夹持中心。"""
    kind = calibration.get("kind")
    if (
        kind not in ("probe", "tcp")
        or calibration.get("length_unit") != "m"
        or calibration.get("tool_frame") != TOOL
    ):
        raise ValueError("请提供 gripper_frame_link 下以米计的探针或 TCP 偏移")
    if calibration.get("model_sha256") != row["model_sha256"] or row["outside_model"]:
        raise ValueError("工具偏移的模型版本不匹配或关节超出模型范围")
    if row["source"] == "follower" and any(calibration.get(k) != row[k] for k in IDENTITY):
        raise ValueError("只允许对当前从臂应用同一台实机、同一校准版本的偏移")
    if row["source"] == "log":
        raise ValueError("历史日志缺少从臂校准指纹，不自动套用工具偏移")
    opening, tolerance = numbers(
        [calibration.get("opening_percent"), calibration.get("opening_tolerance")], (2,), "标定开度与容差"
    )
    if not 0 <= opening <= 100 or not 0 <= tolerance < 100 or abs(row["state"][5] - opening) > tolerance:
        raise ValueError("J6 实际开度与工具偏移的标定开度不匹配")
    offset = transform(calibration.get(f"T_tool_{kind}"), f"T_tool_{kind}")
    offset_id = _offset_id({k: v for k, v in calibration.items() if k != "tool_offset_id"})
    if calibration.get("tool_offset_id") != offset_id:
        raise ValueError("工具偏移文件已改变，请从原始采样重新拟合")
    matrix = np.asarray(row["T_base_tool"]) @ offset
    return {**row, f"T_base_{kind}": matrix.tolist(), "tool_offset_id": offset_id}


def _show(row: Row, as_json: bool) -> None:
    if as_json:
        print(json.dumps(row, allow_nan=False, ensure_ascii=False), flush=True)
        return
    parts = [f"{row['source']}  J6 {row['state'][5]:.2f}%"]
    if "seq" in row:
        parts.append(f"seq {row['seq']}")
    for name in ("tool", "probe", "tcp"):
        if (matrix := row[f"T_base_{name}"]) is not None:
            xyz = np.asarray(matrix)[:3, 3] * 1000
            parts.append(f"{name} XYZ (mm) " + " ".join(f"{v:.3f}" for v in xyz))
    if row["outside_model"]:
        parts.append("超出模型范围 " + ", ".join(row["outside_model"]))
    if row["tool_offset_id"]:
        parts.append(f"偏移编号 {row['tool_offset_id']}")
    if "j3_candidate" in row:
        alt = row["j3_candidate"]
        xyz = np.asarray(alt["T_base_tool"])[:3, 3] * 1000
        parts.append(f"J3 反馈 {row['state'][2]:+.2f}° → 候选 {alt['model_state'][2]:+.2f}°")
        parts.append("候选工具 XYZ (mm) " + " ".join(f"{v:.3f}" for v in xyz))
    print("  |  ".join(parts), flush=True)


def run(args: argparse.Namespace) -> None:
    fk = FollowerFK()
    if args.action == "calibrate-tcp":
        path = args.output.expanduser() if args.output else None
        if path and path.exists():
            raise ValueError(f"禁止覆盖已有文件 {path}")
        if not 0 <= args.opening_tolerance < 100:
            raise ValueError("--opening-tolerance 应在 [0,100) 之间")
        if args.max_error_mm is not None and (not math.isfinite(args.max_error_mm) or args.max_error_mm <= 0):
            raise ValueError("--max-error-mm 必须为正的有限值")
        samples = _collect(fk, args.opening_tolerance) if args.collect else _sample_rows(fk, args.samples)
        result = calibrate_tool(samples, args.kind, args.opening_tolerance)
        maximum = result["fit"]["max_mm"]
        if args.max_error_mm is not None and maximum > args.max_error_mm:
            raise ValueError(
                f"最大固定点残差 {maximum:.4f} mm 超出指定的 {args.max_error_mm:g} mm，未写入偏移文件"
            )
        output = yaml.safe_dump(result, allow_unicode=True, sort_keys=False)
        print(output, end="")
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(output)
            print(f"已保存 {path}", file=sys.stderr)
        return

    j3_offset = getattr(args, "j3_offset_deg", None)
    if j3_offset is not None and (not math.isfinite(j3_offset) or args.tcp):
        raise ValueError("J3 候选偏差须为有限值，不能与原模型的 --tcp 同用")
    offset = read_yaml(args.tcp) if args.tcp else None
    if (
        offset is not None
        and args.state is None
        and not args.motion_log
        and offset.get("source") != "follower"
    ):
        raise ValueError("离线偏移不能用于实机，请显式提供 --state 或使用实测偏移")

    def show(row: Row) -> None:
        if j3_offset is not None:
            row = {**row, "j3_candidate": fk.j3_candidate(row, j3_offset)}
        _show(apply_offset(row, offset) if offset is not None else row, args.json)

    if args.state is not None:
        show(fk.compute(args.state))
    elif args.motion_log:
        for row in log_poses(fk, args.motion_log, args.seq):
            show(row)
    else:
        with read_follower(fk) as sample:
            while True:
                show(sample())
                if not args.watch:
                    break
                time.sleep(0.1)
