# 用途  主摄诊断与从臂 J1 小幅往返联调，默认仅预演。
# 环境  仓库根目录，conda activate dualarmlab
# 入口  python -m scripts.DualArmLab.vision_jog
# 帮助  python -m scripts.DualArmLab.vision_jog --help
# 示例  python -m scripts.DualArmLab.vision_jog --round 1 --diagnostic "$DIAGNOSTIC" --port "$PORT"
# 说明  预演读取主摄与已卸力的从臂。仅 --execute 加现场方向确认可上力。
"""主摄与从臂联调。诊断坐标仅供比较，点动方向必须由现场人员独立指定。"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from .interface import FPS, action_request
from .joints import JOINTS
from .motion_log import MotionLog

PAN = "shoulder_pan"
SIGNS = {"J1+": 1, "J1-": -1}


def scene(rows: list[dict]) -> np.ndarray:
    """只接收同一轮主摄连续八帧的两个目标，输出单位 mm。"""
    if len(rows) != 8 or len({r["diagnostic_sha256"] for r in rows}) != 1:
        raise ValueError("主摄帧数或标定来源不一致")
    points = []
    for r in rows:
        if (r["base_frame"], r["unit"], r["status"], r["allowed_for_motion"]) != (
            "base_link",
            "mm",
            "diagnostic_only",
            False,
        ):
            raise ValueError("需要基座系毫米制诊断数据")
        if not r["cube"] or not r["rim"]:
            raise ValueError("请露出完整盒口，并在盒外裸台面单独放一个方块")
        points.append([r[k]["estimated_base_mm"] for k in ("cube", "rim")])
    p = np.asarray(points, dtype=float)
    if p.shape != (8, 2, 3) or not np.isfinite(p).all() or np.max(np.ptp(p, axis=0)) > 3:
        raise ValueError("坐标缺失或波动超过 3 mm，请检查主摄和目标")
    return np.median(p, axis=0)


def capture_scene(setup, tracker) -> np.ndarray:
    from .calibration import visual

    tracker.guide = None
    with visual.stream(setup, tracker.intr) as (read, _):
        return scene([tracker.analyze(read())[0] for _ in range(8)])


def offsets(sign: int, ticks: int) -> list[int]:
    """一秒渐进、短暂停留、一秒返回、停稳。"""
    if sign not in (-1, 1) or not 1 <= ticks <= 11:
        raise ValueError("J1 点动方向或幅度异常")
    ramp = [sign * round(ticks * (1 - math.cos(math.pi * i / FPS)) / 2) for i in range(FPS + 1)]
    return ramp + [ramp[-1]] * (FPS // 3) + ramp[::-1] + [0] * (FPS // 3)


def tool(fk, state: list[float]) -> np.ndarray:
    row = fk.compute(state)
    if row["outside_model"] or (row["base_frame"], row["length_unit"], row["tool_frame"]) != (
        "base_link",
        "m",
        "gripper_frame_link",
    ):
        raise ValueError(f"FK 坐标系或关节范围异常 {row['outside_model']}")
    return np.array(row["T_base_tool"])[:3, 3] * 1000


def sample(bus) -> dict:
    from . import teleop_guard as guard

    guard._check_calibration(bus, "从臂")
    first = guard._positions(bus, follower=True, torque=0)
    time.sleep(0.22)
    raw = guard._positions(bus, follower=True, torque=0)
    if any(abs(raw[k] - first[k]) > 2 for k in JOINTS):
        raise ValueError("从臂未停稳，请检查支撑")
    return raw


def plan(bus, fk, raw: dict[str, int], key: str) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray]:
    """只由实测关节和人工选择生成轨迹。视觉估计不参与舵机目标计算。"""
    from . import teleop_guard as guard

    counts = bus.resolution(bus.motors[PAN].model) - 1
    ticks = min(11, counts // 360)
    actions: list[dict[str, float]] = []
    last = raw
    for delta in offsets(SIGNS[key], ticks):
        goal = {**raw, PAN: raw[PAN] + delta}
        units = guard._units(bus, goal)
        req = action_request([float(units[k]) for k in JOINTS])
        actual = guard.convert_action(bus, req, last, startup=not actions)
        if actual != goal:
            raise ValueError("关节刻度换算不一致，取消点动")
        actions.append(req)
        last = actual
    start = tool(fk, list(actions[0].values()))
    end = tool(fk, list(actions[FPS].values()))
    return actions, start, end


def compare(original: np.ndarray, fresh: np.ndarray, first: dict, last: dict) -> None:
    if np.max(np.linalg.norm(original - fresh, axis=1)) > 3:
        raise ValueError("目标或相机已移动，请重新预演")
    if any(abs(last[k] - first[k]) > 2 for k in JOINTS):
        raise ValueError("关节已移动，请重新预演")


class JogLog(MotionLog):
    """保留团队逐帧日志，并统计实际 J1 角位移。"""

    def __init__(self, directory: Path):
        super().__init__("replay", directory=directory)
        self.angles: list[float] = []
        self.origin_deg: float | None = None
        self.verified = 0

    def frame(self, start: float, data: dict) -> None:
        if data.get("write_ok") and "state" in data:
            if self.origin_deg is None:
                self.origin_deg = data["action"][0]
            self.angles.append(data["state"][0])
        if data.get("goal_verified"):
            self.verified += 1
        super().frame(start, data)


def run(args: argparse.Namespace) -> None:
    from . import devices, executor, pose
    from .calibration import live_xyz

    folder, setup, tracker = live_xyz.load_model(args.round, args.diagnostic)
    cfg = devices.load_config()
    arm = devices.one_arm(cfg, "follower")
    if arm.robot.port != args.port:
        raise ValueError("从臂端口已改变，请重新核对设备")
    fk = pose.FollowerFK()
    print("主摄实时采样，粗外参仅供预演，禁止自动抓放。", flush=True)
    points = capture_scene(setup, tracker)
    print("方块、盒口估计 XYZ (mm)\n", points.round(2))
    print(f"基座 XY 间距 {np.linalg.norm(points[0, :2] - points[1, :2]):.1f} mm")
    with devices.open_follower(cfg) as follower:
        bus = follower.bus
        raw = sample(bus)
        for key in SIGNS:
            actions, start, end = plan(bus, fk, raw, key)
            if key == "J1+":
                print("从臂", arm.robot.id, "工具参考点 (mm)", start.round(2), "并非夹爪触点")
            diff = np.linalg.norm(points[:, :2] - end[:2], axis=1) - np.linalg.norm(
                points[:, :2] - start[:2], axis=1
            )
            print(
                key,
                f"{actions[0][PAN]:.2f}° → {actions[FPS][PAN]:.2f}° → 原位",
                "位移 (mm)",
                (end - start).round(2),
                "到方块、盒口的 XY 距离变化 (mm)",
                diff.round(2),
            )
        if not args.execute:
            print("预演结束。未上力、未写入。")
            return
        if not sys.stdin.isatty():
            raise ValueError("只接受现场交互终端输入")
        print("六轴将上力，J1 试转不超过 1° 后返回。结束或中断均会卸力，Ctrl+C 可中止。")
        print("确认支撑稳固且允许转动、夹爪悬空、手和线缆离开运动区、可立即断电。")
        then = time.monotonic()
        key = input("45 秒内输入 J1+ 或 J1- 后回车试动一次，其他输入取消 > ").strip()
        if time.monotonic() - then > 45:
            print("已超过 45 秒，未进入执行，未上力。")
            return
        if key not in SIGNS:
            print("未输入有效方向，已取消，未上力。")
            return
        fresh = capture_scene(setup, tracker)

        def plan_from_hold(current: dict[str, int]) -> list[dict[str, float]]:
            # 沿用预演的场景和姿态容差。J2–J6 保持最新原位，不追旧的绝对位置。
            compare(points, fresh, raw, current)
            return plan(bus, fk, current, key)[0]

        with JogLog(folder / "运动联调").session() as log:
            log.event(
                "vision_preview",
                operator_choice=key,
                preview_raw=raw,
                diagnostic_sha256=tracker.source,
                targets_mm=fresh.tolist(),
                allowed_for_motion=False,
            )
            from . import teleop_guard as guard

            executor.run_automatic(follower, log, actions=plan_from_hold, verify_goals=True)
            torque = guard.torque_state(bus)
            status = guard.read_status(bus, "从臂")
            log.event("post_motion", torque=torque, status=status)
            if any(torque.values()):
                raise RuntimeError("退出后仍有力矩，请保持距离并立即检查供电")
            print(f"六轴目标寄存器回读一致 {log.verified}/{len(log.angles)} 帧，位置反馈独立判定。")
            if log.verified != len(log.angles):
                raise RuntimeError("目标回读记录不完整，暂停联调")
            if not log.angles or log.origin_deg is None:
                raise ValueError("缺少实际运动反馈，请检查日志")
            changes = np.subtract(log.angles, log.origin_deg)
            print(
                f"上力期间 J1 实测变化范围 {changes.min():+.2f}° 至 {changes.max():+.2f}°，末帧 {changes[-1]:+.2f}°"
            )
            log.event(
                "jog_feedback",
                verified_frames=log.verified,
                min_deg=float(changes.min()),
                max_deg=float(changes.max()),
                final_deg=float(changes[-1]),
            )
            if max(changes * SIGNS[key]) < 0.4 or abs(changes[-1]) > 0.4 or max(abs(changes)) > 1.5:
                raise ValueError("反馈与小幅往返预期不符，暂停下一步并复查日志。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument(
        "--execute", action="store_true", help="现场输入方向后六轴上力，J1 点动并返回，退出卸力"
    )
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError, KeyError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f"联调停止。{exc} 请检查实际支撑和力矩状态。")


if __name__ == "__main__":
    main()
