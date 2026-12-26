"""SO-101 范围的公共入口。只做数值判断，不接设备，不把反馈容差用于写入。"""

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING or __package__:
    from .joints import JOINTS, joint_label
else:
    from joints import JOINTS, joint_label

ARM_JOINTS = tuple(JOINTS)[:5]
MAX_COUNT = 4095  # SO-101 STS3215。在线检查使用总线报告的分辨率。
LOG_ROUNDING_DEG = 0.0000051  # 五位小数日志，含浮点运算误差。仅用于离线比对。

# 仅在手动跟随的首个成功写入之后，J1–J4 才可短时保持上一目标。
EDGE_JOINTS = ARM_JOINTS[:4]
LEADER_EDGE_COUNTS = 1
TARGET_EDGE_COUNTS = 13  # 主从 J2 行程相差 26 刻度，每端 13。
EDGE_STEP_COUNTS = 11
EDGE_LAG_COUNTS = 34
EDGE_RELEASE_COUNTS = 2
EDGE_TIMEOUT_S = 0.25
LEADER_GRIP_CLOSE_MARGIN_PERCENT = 2
GRIP_FEEDBACK_MARGIN = 12


def valid_endpoints(lo: int, hi: int, maximum: int = MAX_COUNT) -> bool:
    return type(lo) is int and type(hi) is int and 0 <= lo < hi <= maximum


def arm_snapshot(calibration: Mapping[str, Any]) -> list[list[int]]:
    """从已核验的在线总线读取 J1–J5，按固定次序存入数采日志。"""
    bounds = [[calibration[name].range_min, calibration[name].range_max] for name in ARM_JOINTS]
    validate_snapshot(bounds)
    return bounds


def validate_snapshot(bounds: object) -> None:
    """日志快照按 J1–J5 顺序存端点，J6 单独按开度处理。"""
    if not isinstance(bounds, list) or len(bounds) != len(ARM_JOINTS) or not all(
        isinstance(pair, list) and len(pair) == 2 and valid_endpoints(*pair) for pair in bounds
    ):
        raise ValueError("从臂标定范围必须为 J1–J5 各一组 0–4095 内的递增整数端点")


def calibration_ranges(data: Mapping[str, Any], *, include_gripper: bool = False) -> list[list[int]]:
    """按电机顺序解析角度制配置对应的 LeRobot 校准文件，拒绝反向或错位的关节。"""
    bounds = []
    names = tuple(JOINTS) if include_gripper else ARM_JOINTS
    for name in names:
        cal = data[name]
        lo, hi = cal["range_min"], cal["range_max"]
        if (
            type(cal["id"]) is not int or cal["id"] != JOINTS[name]
            or type(cal["drive_mode"]) is not int or cal["drive_mode"] != 0
            or not valid_endpoints(lo, hi)
        ):
            raise ValueError(f"{joint_label(name)} 编号、方向或校准范围异常")
        bounds.append([lo, hi])
    return bounds


def in_count_range(value: object, lo: int, hi: int) -> TypeGuard[int]:
    """严格检查整数反馈或写入目标，拒绝布尔值及小数。"""
    return type(value) is int and lo <= value <= hi


def travel_degrees(lo: int, hi: int, maximum: int = MAX_COUNT) -> float:
    return (hi - lo) * 360 / maximum


def count_degrees(count: int, lo: int, hi: int, maximum: int = MAX_COUNT) -> float:
    """与 LeRobot DEGREES 一致，反馈不裁剪。J6 开度不能套用此公式。"""
    return (count - (lo + hi) / 2) * 360 / maximum


def calibrated_limits(bounds: list[list[int]]) -> dict[str, tuple[float, float]]:
    validate_snapshot(bounds)
    return {
        name: (count_degrees(lo, lo, hi), count_degrees(hi, lo, hi))
        for name, (lo, hi) in zip(ARM_JOINTS, bounds, strict=True)
    }


def model_limits_rad(raw: bytes) -> dict[str, tuple[float, float]]:
    """URDF 只定义模型默认范围，不替代本机标定。"""
    root = ET.fromstring(raw)
    limits = {}
    for name in ARM_JOINTS:
        limit = root.find(f"joint[@name='{name}']/limit")
        if limit is None:
            raise ValueError(f"模型缺少 {name} 限位")
        lo, hi = (float(limit.attrib[k]) for k in ("lower", "upper"))
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
            raise ValueError(f"模型 {name} 限位无效")
        limits[name] = (lo, hi)
    return limits


def outside_joints(angles: Sequence[float], limits: Mapping[str, Sequence[float]]) -> list[str]:
    """只报告越界关节，调用方保留原始角度及其用途对应的处理策略。"""
    return [
        joint_label(name)
        for name, angle in zip(ARM_JOINTS, angles, strict=True)
        if not limits[name][0] <= angle <= limits[name][1]
    ]


def feedback_bounds(
    name: str, lo: int, hi: int, maximum: int, *, follower: bool, leader_step: int | None
) -> tuple[int, int]:
    """只有主臂小步连续跟随和 J6 反馈有容差。J5 永远保留单圈检查。"""
    if name == "gripper":
        span = hi - lo
        margin = min(GRIP_FEEDBACK_MARGIN, span // 100)
        lo -= margin if follower else span * LEADER_GRIP_CLOSE_MARGIN_PERCENT // 100
        hi += margin
    elif not follower and name in EDGE_JOINTS and leader_step is not None and leader_step <= EDGE_STEP_COUNTS:
        lo -= LEADER_EDGE_COUNTS
        hi += LEADER_EDGE_COUNTS
    return max(0, lo), min(maximum, hi)


def count_margin(value: int, lo: int, hi: int) -> int:
    """写入目标必须有非负余量，不得借用反馈容差。"""
    return min(value - lo, hi - value)


def verify_feedback(frames: Sequence[dict], bounds: list[list[int]]) -> None:
    """即使姿态在 URDF 内，也不能掩盖采集快照与实际反馈不一致。"""
    validate_snapshot(bounds)
    for frame in frames:
        raw = frame.get("follower_raw") or {}
        for j, (lo, hi) in enumerate(bounds):
            count = raw.get(f"J{j + 1}")
            if not in_count_range(count, lo, hi):
                raise ValueError(f"周期 {frame['seq']} 从臂 J{j + 1} 缺少有效标定范围内的原始反馈")
            if not math.isclose(
                count_degrees(count, lo, hi), frame["state"][j], rel_tol=0, abs_tol=LOG_ROUNDING_DEG
            ):
                raise ValueError(f"周期 {frame['seq']} 从臂 J{j + 1} 原始反馈与标定换算不一致")


def verify_logged_angle(
    angle: float, lo: int, hi: int, *, label: str, index: int, source: str, target: int | None = None
) -> None:
    """日志 action 从 target_raw 反算，仅允许序列化舍入误差。不要传入 action_requested。"""
    if not abs(angle) <= count_degrees(hi, lo, hi) + LOG_ROUNDING_DEG:
        raise ValueError(f"{source} 第 {index} 项 {label} 超过从臂标定范围")
    if source == "action":
        if not in_count_range(target, lo, hi) or not math.isclose(
            angle, count_degrees(target, lo, hi), rel_tol=0, abs_tol=LOG_ROUNDING_DEG
        ):
            raise ValueError(f"周期 {index + 1} {label} 请求与原始目标不一致")
