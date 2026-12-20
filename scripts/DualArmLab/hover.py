"""主摄定位单个黑方块，白色从臂空爪接近、悬停、退回。默认只读预演。"""

from __future__ import annotations

import argparse
import json
import select
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import yaml

from . import pose
from .calibration import core, visual, workflow
from .geometry import BASE, TOOL, numbers, read_yaml, transform
from .hover_plan import HOLD_FRAMES, Arm, PathPlan
from .hover_vision import FRAMES, SIDE_MM, Cube, locate
from .interface import FPS, action_request, read_json
from .joints import JOINTS
from .motion_log import MotionLog
from .vision_calibration import Intrinsics, TopCalibration
from .vision_jog import sample

if TYPE_CHECKING:
    from lerobot.robots.so_follower import SO101Follower

    from .executor import Observation
    from .wrist_turns import WristTurns


@dataclass(frozen=True)
class Setup:
    camera: TopCalibration
    arm: Arm
    validated_hull: np.ndarray | None

    def check_area(self, cube: Cube) -> None:
        if self.validated_hull is not None:
            distance = cv2.pointPolygonTest(self.validated_hull, tuple(cube.top_mm[:2].tolist()), True)
            if not np.isfinite(distance) or distance < 0:
                raise ValueError("方块超出本轮实测验证区域，取消接近")


def read_start(row: dict, reference: Path, *, execute: bool = False) -> np.ndarray:
    saved = read_json(reference)
    if (
        saved.get("purpose") != "hover_start_reference"
        or saved.get("source") != "follower"
        or saved.get("outside_model") != []
        or any(saved.get(key) != row[key] for key in pose.IDENTITY)
    ):
        raise ValueError("悬停起点与当前从臂、舵机校准或模型不匹配")
    if execute and saved.get("allowed_for_motion") is not True:
        raise ValueError("当前示教起点仅作参考，不能作为实机途经点")
    return numbers(saved["state"], (6,), "悬停起点")


def check_start(row: dict, reference: Path) -> None:
    """未要求规划到示教起点时，只比较关节，不生成回位动作。"""
    if not reference.exists():
        return
    start = read_start(row, reference)
    current = numbers(row["state"], (6,), "当前读数")
    differences = [
        f"J{i + 1} {delta:+.2f}°"
        for i, delta in enumerate(current[:5] - start[:5])
        if abs(delta) > pose.MAX_STATIC_SPREAD_DEG
    ]
    if differences:
        raise ValueError(f"当前姿态偏离已保存起点，{'，'.join(differences)}。未自动回位")
    # 手动张爪不会改变 J1–J5。实际 J6 仍须通过 diagnostic 或 verified 的开度核对。
    print(f"已核对悬停起点 J1–J5，J6 保存开度 {start[5]:.2f}%，当前 {current[5]:.2f}%")


def diagnostic(
    folder: Path, digest: str, row: dict, setup: dict, fk: pose.FollowerFK, *, closed_preview: bool = False
) -> tuple:
    """直接读取已留档的双指复核。候选偏移与主摄矩阵只能预演，不提供转正开关。"""
    scene = read_json(folder / "scene.json")
    record = read_json(folder / "分析.json")
    source = record["sources"]["C"]
    sample_path = folder.parent / source["folder"] / "sample.json"
    hover = read_json(sample_path)
    for doc in (scene, record, hover):
        if doc["status"] != "diagnostic_only" or doc["allowed_for_motion"] is not False:
            raise ValueError("必须使用原始双指诊断记录")
    if (
        core.digest(sample_path) != source["sha256"]
        or core.digest(folder / "scene.json") != hover["source_scene_sha256"]
        or scene["setup_id"] != setup["setup_id"]
        or scene["top_intrinsics_sha256"] != digest
        or scene["length_unit"] != "m"
        or scene["base_frame"] != BASE
        or scene["j3_offset_deg"] != record["applied_in_model_only_deg"]
        or scene["estimated_table_z_base_mm"] != record["desk_z_assumed_mm"]
        or record["cube_mm"] != SIDE_MM
        or any(hover["row"][key] != row[key] for key in pose.IDENTITY)
    ):
        raise ValueError("诊断来源、标定轮次或从臂与当前读数不符")
    opening = hover["row"]["state"][5]
    if closed_preview:
        if not 0 <= row["state"][5] <= 1:
            raise ValueError("闭爪预演仅适用于开度 0–1% 的空爪")
        # 活动指偏移随开度改变。此处只看固定指模型，绝不把它当作双指实测。
        arm = Arm(fk, [scene["assumed_fixed_tip_mm"]], scene["j3_offset_deg"], single_probe=True)
        return arm, scene["T_base_camera"], scene["estimated_table_z_base_mm"], None
    if abs(opening - row["state"][5]) > 1:
        raise ValueError(f"当前 J6 开度 {row['state'][5]:.2f}%，不能套用 {opening:.2f}% 开度的双指偏移")
    tips = record["hover_using_average_top_reference"]
    arm = Arm(fk, [tips["fixed_effective_mm"], tips["moving_effective_mm"]], scene["j3_offset_deg"])
    return arm, scene["T_base_camera"], scene["estimated_table_z_base_mm"], None


def verified(
    folder: Path, files: list[Path], row: dict, setup: dict, fk: pose.FollowerFK, *, closed: bool = False
) -> tuple:
    """沿用视觉组原始留出图验证和两指独立固定点标定。绝不将候选 J3 补偿带入实机。"""
    current, _, extr = workflow.models(folder)
    _, report = workflow.evaluate_validation(folder, block_only=True)
    if (
        current != setup
        or report["passed"] is not True
        or report["synthetic"] is not False
        or extr.get("allowed_for_motion", True) is not True
    ):
        raise ValueError("没有本轮通过实测验证的主摄到底座外参")
    if len(files) != 2:
        raise ValueError("需要两个指尖各自的标定")
    tips = []
    for file in files:
        calibration = read_yaml(file)
        if (
            calibration.get("kind") != "probe"
            or calibration.get("source") != "follower"
            or calibration.get("allowed_for_motion", True) is not True
        ):
            raise ValueError("需要当前从臂两指尖各自的实测 probe 文件")
        pose.apply_offset(row, calibration)
        if closed and (calibration["opening_percent"] > 1 or row["state"][5] > 1):
            raise ValueError("闭爪悬停需要开度不超过 1% 的实测标定和当前读数")
        if not 0 <= float(numbers(calibration["fit"]["max_mm"], (), "指尖拟合最大残差")) <= 5:
            raise ValueError("指尖固定点拟合最大残差超过 5 mm")
        tips.append(np.asarray(calibration["T_tool_probe"])[:3, 3] * 1000)
    span = np.linalg.norm(tips[0] - tips[1])
    if not (0 < span <= SIDE_MM if closed else SIDE_MM < span < 60):
        raise ValueError("请核实两指尖标定文件和夹爪开度")
    return (
        Arm(fk, tips),
        core.transform_in_meters(extr),
        setup["table_z_base_mm"],
        np.asarray(report["validated_hulls_base_xy_mm"]["block_top"], dtype=np.float32),
    )


def configure(args: argparse.Namespace, profile: tuple, fk: pose.FollowerFK, row: dict) -> Setup:
    root, setup, intr, digest = profile
    if (
        row["source"] != "follower"
        or row["model_sha256"] != fk.model_sha256
        or row["tool_frame"] != TOOL
        or row["outside_model"]
        or setup["block_top_height_mm"] != SIDE_MM
    ):
        raise ValueError("请检查从臂、关节限位和 20 mm 方块高度")
    if args.diagnostic:
        arm, matrix, z, hull = diagnostic(
            args.diagnostic.expanduser(),
            digest,
            row,
            setup,
            fk,
            closed_preview=getattr(args, "closed_preview", False),
        )
    else:
        closed_tips = getattr(args, "closed_tips", None)
        arm, matrix, z, hull = verified(
            root, closed_tips or args.tips, row, setup, fk, closed=bool(closed_tips)
        )
    k = Intrinsics(
        setup["setup_id"],
        setup["camera_device"],
        "real",
        numbers(intr["camera_matrix"], (3, 3), "K"),
        np.asarray(intr["distortion_coefficients"], dtype=float),
        tuple(setup["image_size"]),
    )
    camera = TopCalibration(
        k,
        transform(matrix, "T_base_camera"),
        np.array([0, 0, 1]),
        float(numbers(z, (), "桌面 Z")) / 1000,
        None,
    )
    if camera.t_base_camera[2, 2] >= 0 or camera.t_base_camera[2, 3] <= camera.table_d_m:
        raise ValueError("请检查主摄矩阵方向")
    return Setup(camera, arm, hull)


def capture(profile: tuple) -> list[np.ndarray]:
    _, cfg, intr, _ = profile
    with visual.stream(cfg, intr) as (read, _):
        return [read() for _ in range(FRAMES)]


def preview(args: argparse.Namespace, profile: tuple, fk: pose.FollowerFK, row: dict, frames: list) -> tuple:
    setup = configure(args, profile, fk, row)
    cube = locate(setup.camera, frames)
    setup.check_area(cube)
    print(f"主摄连续 {FRAMES} 帧，方块顶心像素 {cube.pixel.round(1)}，底座 XYZ {cube.top_mm.round(1)} mm")
    via = getattr(args, "via_start", None)
    if via is not None:
        ready = read_start(row, via.expanduser(), execute=getattr(args, "execute", False))
        path = setup.arm.via_start(row["state"], ready, cube.top_mm)
    else:
        path = setup.arm.plan(row["state"], cube.top_mm)
    centre = path.tips_mm.mean(axis=1)
    gaps = path.tips_mm[-1, :, 2] - cube.top_mm[2]
    single = len(gaps) == 1
    if single:
        print("仅预演固定指尖模型，未验证闭爪时双指的实际位置。")
    labels = {0: "实际出发", path.lift_end: "直抬结束"}
    if path.ready_index is not None:
        labels[path.ready_index] = "示教起点，停稳 1 秒"
    labels[len(centre) - 1] = "悬停"
    print("固定指尖估计 XYZ (mm)" if single else "指尖中点估计 XYZ (mm)")
    for index, label in labels.items():
        print(f"{index / FPS:5.1f}s  {label}", centre[index].round(1))
    print(f"悬停时估计指尖距方块顶面 {min(gaps):.1f} mm，J4 最大绝对值 {max(abs(path.outbound[:, 3])):.1f}°")
    print(
        f"单程约 {(len(path.outbound) - 1) / FPS:.1f} 秒，悬停 {HOLD_FRAMES / FPS:g} 秒，原路退回。全程保持 J6 开度。"
    )
    if args.save:
        folder = args.save.expanduser()
        folder.mkdir(parents=True, exist_ok=False)
        for i, frame in enumerate(frames):
            if not cv2.imwrite(str(folder / f"top{i:02d}.png"), frame):
                raise OSError("主摄原图保存失败")
        data = {
            "allowed_for_motion": False,
            "status": "preview_only",
            "setup_id": profile[1]["setup_id"],
            "top_intrinsics_sha256": profile[3],
            "j3_model_offset_deg": setup.arm.offset,
            "top_pixel": cube.pixel.tolist(),
            "top_mm": cube.top_mm.tolist(),
            "shape_max_rms_px": cube.fit_px,
            "outbound_frames": len(centre),
            "fps": FPS,
            "lift_end": path.lift_end,
            "ready_index": path.ready_index,
            "ready_state": None if path.ready_index is None else path.outbound[path.ready_index].tolist(),
            "tip_reference": "fixed_model_only" if single else "two_tips",
            "hold_frames": HOLD_FRAMES,
            "tip_gaps_mm": gaps.tolist(),
            "outbound_tips_mm": path.tips_mm.tolist(),
            "joint_min": path.outbound.min(axis=0).tolist(),
            "joint_max": path.outbound.max(axis=0).tolist(),
        }
        for name, value in (("start", row), ("preview", data)):
            (folder / f"{name}.json").write_text(
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
        print("预演记录", folder)
    return setup, cube, path


def check_tracking(index: int, obs: Observation, path: PathPlan, requests: np.ndarray) -> None:
    """目标寄存器回读成功并不表示轴已转动。悬停和回程结束时额外检查收敛。"""
    error = abs(requests[index] - numbers(obs.state, (6,), "实际位置"))
    settled = (
        len(path.outbound) + FPS <= index < len(path.outbound) + HOLD_FRAMES
        or index >= len(requests) - FPS // 2
    )
    if path.ready_index is not None:
        # 反向重放时，停顿区间也会反向。两个方向都检查抵达后的后半秒。
        settled |= FPS // 2 <= index - path.ready_index <= FPS
        if len(requests) > len(path.outbound) + FPS:
            back = len(requests) - FPS - 1 - path.ready_index - FPS
            settled |= FPS // 2 <= index - back <= FPS
    excess = np.flatnonzero(error > [*([0.7 if settled else 2.0] * 5), 1.0])
    if excess.size:
        raise RuntimeError(f"J{int(excess[0]) + 1} 实测位置没有跟上轨迹，停止运动")


def execute(
    follower: SO101Follower, raw: dict[str, int], setup: Setup, cube: Cube, path: PathPlan, profile: tuple
) -> None:
    if (
        setup.validated_hull is None
        or setup.arm.offset
        or len(setup.arm.tips) != 2
        or setup.camera.intrinsics.source != "real"
        or not sys.stdin.isatty()
    ):
        raise ValueError("实机只接受通过实测验证的标定和现场终端确认")
    _confirm_and_follow(follower, raw, setup, cube, path, profile)


def _confirm_and_follow(
    follower: SO101Follower,
    raw: dict[str, int],
    setup: Setup,
    cube: Cube,
    path: PathPlan,
    profile: tuple,
    *,
    trial_check: Callable[[Cube], None] | None = None,
    hold: bool = False,
    start_only: bool = False,
    return_to_start: bool = False,
    log_directory: Path | None = None,
    turns: WristTurns | None = None,
) -> None:
    """入口先完成各自标定与路线预检。两种模式共用现场确认、复拍和反馈保护。"""
    from . import executor, teleop_guard

    if not sys.stdin.isatty() or setup.camera.intrinsics.source != "real" or len(setup.arm.tips) != 2:
        raise ValueError("需要现场终端、真实主摄和双指模型")
    setup.check_area(cube)
    trial = trial_check is not None
    if start_only and (not trial or not hold or path.ready_index != len(path.outbound) - 1):
        raise ValueError("回起点模式只能执行到示教起点并保持")
    if return_to_start and (not trial or not hold or start_only):
        raise ValueError("自动回位需要完整的空爪试停轨迹")
    if return_to_start:
        requests = path.round_trip(to_start=True)
    else:
        requests = path.one_way() if hold else path.round_trip()
    if trial_check is not None:
        trial_check(cube)
        print("本次只做局部空爪试停，使用接触对照和指尖模型。未完成正式精度验收。")
        if path.contact_z_mm is not None:
            print("输入执行口令即确认空爪指尖正轻触裸桌面。若悬空或有垫块，请直接回车取消。")
        print(
            f"J1–J5 跟随容差 {executor.TRIAL_LAG_DEG:g}°，轨迹速度上限 "
            f"{setup.arm.speed_deg_s:g}°/秒、{setup.arm.speed_mm_s:g} mm/秒，J6 保持原开度。"
        )
    print("仅限无障碍空桌。确认相机与底座未动，原位有支撑、路径畅通、人和线缆离开运动区，可立即断电。")
    if return_to_start:
        print(f"悬停 {HOLD_FRAMES / FPS:g} 秒后自动返回示教起点并保持上力。回位结束后先托稳再输入 RELEASE。")
    elif hold:
        print("到位后保持上力，无自动回程。请留在现场，结束时先托稳再输入 RELEASE。")
    print("将给六轴上力，途中 Ctrl+C 中止并卸力，失去支撑时手臂可能下落。")
    confirm = "START" if start_only else "HOVER"
    start = time.monotonic()
    if (
        input(f"45 秒内输入 {confirm} 并回车执行一次，其余取消 > ").strip() != confirm
        or time.monotonic() - start > 45
    ):
        print("已取消，未上力。")
        return
    fresh = locate(setup.camera, capture(profile))
    setup.check_area(fresh)
    if trial_check is not None:
        trial_check(fresh)
    if np.linalg.norm(fresh.top_mm - cube.top_mm) > 2:
        raise ValueError("确认期间方块位置已改变，请重新预演")
    checked = time.monotonic()
    actions = [action_request(q.tolist()) for q in requests]

    def from_hold(current: dict[str, int]) -> list[dict[str, float]]:
        if time.monotonic() - checked > 2 or any(abs(current[n] - raw[n]) > 2 for n in JOINTS):
            raise ValueError("起点变动或主摄读数已过期，取消上力")
        return actions

    history: deque[tuple[int, np.ndarray]] = deque(maxlen=teleop_guard.MAX_FPS // 2 + 1)
    actual = path.tips_mm[0]
    hover_index = len(path.outbound) - 1
    pause_end = hover_index + HOLD_FRAMES
    hover_logged = False

    def report_hover() -> None:
        nonlocal hover_logged
        offset = actual.mean(axis=0) - fresh.top_mm
        xy = float(np.linalg.norm(offset[:2]))
        log.event(
            "hover_hold",
            target=path.outbound[-1].tolist(),
            tip_minus_cube_mm=offset.tolist(),
            horizontal_error_mm=xy,
        )
        hover_logged = True
        print(f"去程结束，按关节反馈估算指尖中点相对方块顶心 XYZ {offset.round(1)} mm。")
        print(f"水平偏差约 {xy:.1f} mm，离方块顶面约 {offset[2]:.1f} mm。")

    def monitor(index: int, obs: Observation) -> None:
        nonlocal actual
        state = numbers(obs.state, (6,), "实际位置")
        if trial:
            # 执行器用已下发的原始刻度核对 J1–J5。另查持续有指令变化却无响应的轴。
            if abs(requests[index, 5] - state[5]) > 1:
                raise RuntimeError("J6 实测开度偏离起步开度超过 1 个百分点")
            history.append((index, state[:5]))
            if len(history) == history.maxlen:
                delta = abs(requests[index, :5] - requests[history[0][0], :5])
                span = np.ptp([q for _, q in history], axis=0)
                stuck = np.flatnonzero((delta > 6) & (span < 0.25))
                if stuck.size:
                    raise RuntimeError(f"J{stuck[0] + 1} 连续半秒没有响应，停止运动")
        else:
            check_tracking(index, obs, path, requests)
        entering = path.ready_index is not None and index < path.ready_index
        hovering = index >= hover_index and (not return_to_start or index <= pause_end)
        turning = trial and (start_only or entering or (path.turn_on_approach and not hovering))
        actual = setup.arm.forward(
            state, require_down=not turning, entry_cube=fresh.top_mm if turning else None
        )
        lower = actual[:, 2].min()
        near = np.linalg.norm(actual.mean(axis=0)[:2] - fresh.top_mm[:2]) < 50
        floor = fresh.top_mm[2] - SIDE_MM
        if trial and path.contact_z_mm is not None and index <= path.lift_end:
            # 只在起始直抬阶段对照本次触桌反馈，留出编码器量化余量。转向前恢复桌面检查。
            floor = path.tips_mm[0, :, 2].min() - 0.5
        if lower <= floor or (near and lower < fresh.top_mm[2] + 20):
            raise RuntimeError("反馈估算的指尖净空不足，停止运动")
        # 每个动作帧通常会读两次反馈。只在回位前记录一次悬停偏差。
        if return_to_start and index == pause_end and not hover_logged:
            report_hover()
            print("悬停结束，正在自动回到示教起点。", flush=True)

    arrived = False

    def release_requested() -> bool:
        nonlocal arrived
        if not arrived:
            import termios

            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            arrived = True
            if start_only or return_to_start:
                height = float(actual.mean(axis=0)[2] - fresh.top_mm[2] + SIDE_MM)
                log.event("start_hold", target=requests[-1].tolist(), height_mm=height)
                print(f"起点指令已发完，按反馈估算指尖中点离桌 {height:.1f} mm。")
            else:
                report_hover()
            print("正在保持，现场核对位置。请勿离开。托稳后输入 RELEASE 并回车卸力。", flush=True)
        if not select.select([sys.stdin], [], [], 0)[0]:
            return False
        command = sys.stdin.readline()
        if not command:
            raise EOFError("现场终端断开")
        return command.strip() == "RELEASE"

    directory = log_directory or Path.home() / "dualarmlab-logs" / "hover"
    with MotionLog("replay", directory=directory).session() as log:
        log.event(
            "hover",
            mode="start_only" if start_only else "contact_trial" if trial else "verified",
            j3_model_offset_deg=setup.arm.offset,
            tip_offsets_mm=setup.arm.tip_offsets(float(requests[0, 5])).tolist(),
            ready_index=path.ready_index,
            contact_z_mm=path.contact_z_mm,
            table_contact_confirmed=trial and path.contact_z_mm is not None,
            return_to_start=return_to_start,
            hold_at_target=hold and not return_to_start,
            final_joints=requests[-1].tolist(),
            speed_deg_s=setup.arm.speed_deg_s,
            speed_mm_s=setup.arm.speed_mm_s,
            setup_id=setup.camera.intrinsics.calibration_id,
            cube_mm=fresh.top_mm.tolist(),
            target_mm=path.tips_mm[-1].mean(axis=0).tolist(),
            outbound_frames=len(path.outbound),
        )
        if turns is not None:
            turns.recover(follower.bus, raw, log)
        executor.run_automatic(
            follower,
            log,
            actions=from_hold,
            verify_goals=True,
            check_feedback=monitor,
            hold_until=release_requested if hold else None,
            trial_speed_deg_s=setup.arm.speed_deg_s if trial else None,
        )
        power = teleop_guard.torque_state(follower.bus)
        log.event("post_motion", torque=list(power.values()))
        if any(power.values()):
            raise RuntimeError("退出后仍有力矩，请保持距离并立即检查供电")
        print("已结束保持并卸力。" if hold else "已完成悬停往返并卸力。")


def run(args: argparse.Namespace) -> None:
    if getattr(args, "closed_preview", False) and (not args.diagnostic or args.execute):
        raise ValueError("闭爪模型仅供诊断预演，禁止上力")
    if args.execute and (
        args.diagnostic or args.offline or not (args.tips or getattr(args, "closed_tips", None))
    ):
        raise ValueError("诊断数据和离线帧只能预演，禁止上力")
    profile = visual.calibration("top", args.round)
    fk = pose.FollowerFK()
    if args.offline:
        folder = args.offline.expanduser()
        row = read_json(folder / "start.json")
        frames = [cv2.imread(str(folder / f"top{i:02d}.png")) for i in range(FRAMES)]
        if any(frame is None for frame in frames):
            raise ValueError("缺少预演所需的主摄原图")
        preview(args, profile, fk, row, frames)
        print("离线预演完成。未连接设备。")
        return

    from . import devices, executor, teleop_guard

    cfg = devices.load_config()
    arm = devices.one_arm(cfg, "follower")
    with devices.open_follower(cfg) as follower:
        frames = capture(profile)
        raw = sample(follower.bus)
        state = teleop_guard._units(follower.bus, raw)
        row = fk.compute(
            [state[name] for name in JOINTS],
            source="follower",
            arm_id=arm.robot.id,
            servo_calibration_sha256=core.digest(devices.calibration_path(arm)),
        )
        if args.via_start is None:
            check_start(row, visual.ROOT / "data" / "hover_start.json")
        setup, cube, path = preview(args, profile, fk, row, frames)
        executor._check_sequence(follower.bus, [action_request(q.tolist()) for q in path.round_trip()], raw)
        if not args.execute:
            print("已核对从臂校准范围。只读预演完成，未上力、未写入。")
            return
        execute(follower, raw, setup, cube, path, profile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--round", type=int, default=1, help="主摄标定轮次，默认 1")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--diagnostic", type=Path, help="双指复核目录，仅预演")
    parser.add_argument("--closed-preview", action="store_true", help="仅诊断闭爪固定指尖，不允许执行")
    parser.add_argument("--via-start", type=Path, help="从实际反馈先抬离桌面，再经过指定的悬停起点 JSON")
    modes.add_argument(
        "--closed-tips",
        type=Path,
        nargs=2,
        metavar=("FIXED", "MOVING"),
        help="闭爪空载悬停，使用两个闭爪实测指尖和已验证外参，不执行抓取",
    )
    modes.add_argument(
        "--tips",
        type=Path,
        nargs=2,
        metavar=("FIXED", "MOVING"),
        help="两指尖独立实测的 probe 文件，使用视觉组本轮已验证外参",
    )
    parser.add_argument("--offline", type=Path, help="读取留档的 start.json 和 top00–05.png，不连接硬件")
    parser.add_argument("--save", type=Path, help="保存本次预演到新目录")
    parser.add_argument("--execute", action="store_true", help="重新取景并经现场确认后，执行一次悬停往返")
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        parser.exit(130, "已中止悬停流程。\n")
    except (KeyError, ValueError, RuntimeError, OSError, EOFError, yaml.YAMLError, cv2.error) as exc:
        parser.exit(1, f"悬停已停止。{exc}\n")


if __name__ == "__main__":
    main()
