"""SO-101 空爪试停。经示教起点接近方块，可选悬停三秒后回到该起点并保持。"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from . import hover, joint_ranges, pose
from .calibration import visual
from .calibration.core import digest, stamp
from .geometry import numbers
from .hover_plan import GAP_MM, HOLD_FRAMES, Arm, PathPlan
from .hover_vision import FRAMES, SIDE_MM, Cube, detect, locate
from .interface import FPS, HOVER_TRIAL_SPEEDS, PICK_SPEEDS, action_request, read_json
from .joints import JOINTS
from .vision_calibration import Intrinsics, TopCalibration

if TYPE_CHECKING:
    from lerobot.motors import SerialMotorsBus

    from .wrist_turns import WristTurns

# V2 底座与原装闭爪的模型值。手眼结果、诊断外参和曾经下发的目标均不作输入。
TABLE_Z = -2.4
TIPS = [[1.9, 0, 6.298], [-3.5, 0, 3.9]]
# 空爪伸出时 J2、J3 会有负载偏差。仅增加去程终点净空，不改桌高、物高或舵机参数。
TRIAL_GAP_MM = GAP_MM + 15.0
PARK_SAMPLES = 20


class JawFK(pose.FollowerFK):
    """带有活动指行程的运动学模型，实机参数从经过校验的舵机读取。"""

    jaw_travel_deg: float


class ServoFK(JawFK):
    """本轮单程试停以读取并核对过的舵机行程判定原始角度，保留共用 URDF 的几何和哈希。"""

    def __init__(self, bus: SerialMotorsBus) -> None:
        from . import teleop_guard

        super().__init__()
        teleop_guard._check_calibration(bus, "从臂")
        low = teleop_guard._units(bus, {k: c.range_min for k, c in bus.calibration.items()})
        high = teleop_guard._units(bus, {k: c.range_max for k, c in bus.calibration.items()})
        self.limits = {n: np.array([low[n], high[n]]) for n in pose.ARM_JOINTS}
        jaw = bus.calibration["gripper"]
        resolution = bus.resolution(bus.motors["gripper"].model)
        self.jaw_travel_deg = joint_ranges.travel_degrees(jaw.range_min, jaw.range_max, resolution - 1)


class ServoArm(Arm):
    """原装活动指绕 J6 旋转。轴心由 web-twin 的 gripper_link 换到 gripper_frame_link，单位 mm。"""

    speeds = PICK_SPEEDS

    def __init__(self, fk: JawFK, shift: float, speed: float | None) -> None:
        super().__init__(fk, TIPS, shift, trial_speed=speed)
        self.jaw_travel_deg = fk.jaw_travel_deg

    def check_limits(self, raw: np.ndarray, model: np.ndarray) -> None:
        # J3 修正只影响几何，不改变电机行程，也不将它二次计入原始目标。
        for i, (angle, (lo, hi)) in enumerate(zip(raw[:5], self.limits, strict=True), 1):
            if not lo <= angle <= hi:
                raise ValueError(f"J{i} {angle:.2f}° 超出本机校准范围 {lo:.2f}° 至 {hi:.2f}°")

    def tip_offsets(self, opening: float) -> np.ndarray:
        tips = self.tips.copy()
        # 活动指轴心在工具系的 XZ 投影，转轴沿工具 -Y。按本机编码器行程换算增量。
        hinge = np.array([-28.1, -74.7274])
        x, z = tips[1, [0, 2]] - hinge
        angle = math.radians(self.jaw_travel_deg * opening / 100)
        c, s = math.cos(angle), math.sin(angle)
        tips[1, [0, 2]] = hinge + [c * x - s * z, s * x + c * z]
        return tips


def elbow_offset(measurements: np.ndarray) -> float:
    """根据三次 J2 到 J4 轴心距拟合模型角度，绝不修改舵机校准。"""
    q, span = numbers(measurements, (3, 2), "肘角与轴心距").T
    a, b = np.hypot(112.57, 28), np.hypot(134.9, 5.2)
    angle = 90 - np.rad2deg(np.arctan2(28, 112.57) + np.arctan2(5.2, 134.9))
    grid = np.linspace(-10, 10, 2001)
    radians = np.deg2rad(q[:, None] + grid + angle)
    residual = np.sqrt(a**2 + b**2 + 2 * a * b * np.cos(radians)) - span[:, None]
    index = np.argmin(np.mean(residual**2, axis=0))
    if np.ptp(q) < 30 or abs(grid[index]) >= 10 or np.max(abs(residual[:, index])) > 1:
        raise ValueError("三组肘角轴距不一致")
    return float(grid[index])


def align(board_xy: np.ndarray, touched: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """四角拟合无缩放刚体。首尾两次中心触点留作交叉检查。"""
    src = numbers(board_xy, (6, 2), "五圆坐标")
    dst = numbers(touched, (6, 3), "指尖坐标")
    a, b = src[1:5], dst[1:5, :2]
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    r = vt.T @ u.T
    t = b.mean(0) - r @ a.mean(0)
    errors = np.linalg.norm(src @ r.T + t - dst[:, :2], axis=1)
    if np.linalg.det(r) < 0 or errors.max() > 5 or np.max(abs(dst[:, 2] - (TABLE_Z + 4))) > 10:
        raise ValueError("主摄点序、板高或接触对照不匹配")
    matrix = np.eye(4)
    matrix[:2, :2] = r
    matrix[:3, 3] = [*t, TABLE_Z + 4]
    return matrix, errors


@dataclass
class Trial:
    setup: hover.Setup
    parked: np.ndarray
    ready: np.ndarray
    anchors: np.ndarray
    table_contact: bool = False
    scene_cube: Cube | None = None

    def check(self, cube: Cube) -> None:
        top = numbers(cube.top_mm, (3,), "方块顶心")
        if self.scene_cube is not None and np.linalg.norm(top - self.scene_cube.top_mm) > 2:
            raise ValueError("方块与本次换位原图不一致，请重新采样")
        # 主摄目标的水平可达性由实际起步姿态和完整轨迹决定。
        height = top[2] - TABLE_Z
        if abs(height - SIDE_MM) > 0.01:
            raise ValueError(f"方块顶面离桌 {height:.2f} mm，需要 {SIDE_MM:g} mm")

    def plan(self, state: object, cube: Cube, *, start_only: bool = False) -> PathPlan:
        self.check(cube)
        seed = numbers(state, (6,), "停放姿态")
        arm = self.setup.arm
        tips = arm.forward(seed, require_down=False)
        parked_tips = arm.forward(self.parked, require_down=False)
        displacement = np.linalg.norm(tips - parked_tips, axis=1).max()
        height = tips[:, 2].min() - TABLE_Z
        delta = seed - self.parked
        if self.scene_cube is not None and (np.max(abs(delta)) > 0.3 or displacement > 1):
            raise ValueError("当前关节与本次换位停放记录不一致，请重新采样")
        contact_z = None
        if self.table_contact and abs(height) <= 5:
            if np.max(abs(delta)) > 0.3 or displacement > 1:
                raise ValueError("从臂已经离开刚才记录的触桌姿态")
            contact_z = float(parked_tips[:, 2].min())
        # 保留旧测量索引的相对位置复核。新会话直接使用本轮停稳读数，不与旧姿态比角度。
        if (
            (height < 0 and contact_z is None)
            or displacement > 40
            or abs(delta[0]) > 15
            or abs(delta[1] + delta[2]) > 12
            or abs(delta[3]) > 8
            or abs(delta[4]) > 1
        ):
            raise ValueError(
                f"请核对自然停放位置。指尖距停放点 {displacement:.1f} mm，"
                f"离桌 {height:.1f} mm，当前关节 {seed.round(1)}"
            )
        ready = numbers(self.ready, (6,), "示教起点")
        ready[5] = seed[5]
        entry = arm.to_start(seed, ready, cube.top_mm, contact_z_mm=contact_z, reorient=True)
        if start_only:
            return entry
        # 大开度时两指不等高。抬高中点来保留较低一指的净空，末帧再按逆解复核。
        spread = float(np.ptp(entry.tips_mm[-1, :, 2]))
        gap = max(TRIAL_GAP_MM, 50 + spread / 2 + 1)
        # 高位允许空中翻腕，悬停终点仍须朝下。
        for pitch in (78, 74, 70, 67, 64, 61):
            try:
                path = arm.plan(ready, cube.top_mm, pitch_deg=pitch, gap_mm=gap, allow_high_start=True)
                path.check_cube(cube.top_mm)
                if path.tips_mm[-1, :, 2].min() < cube.top_mm[2] + 50:
                    raise ValueError("终点最低指尖距方块顶面不足 50 mm")
            except ValueError as exc:
                reason = str(exc)
                continue
            q = path.outbound
            if np.max(abs(q[:, 3])) > 90:
                reason = f"J4 最大绝对角度 {np.max(abs(q[:, 3])):.2f}°，超过 90°"
                continue
            if q[:, 2].min() < -36:
                reason = f"J3 最小角度 {q[:, 2].min():.2f}°，低于 -36°"
                continue
            if np.max(abs(q[:, 4] - ready[4])) > 1:
                reason = "接近方块时 J5 相对示教起点变化超过 1°"
                continue
            return entry.then(path)
        raise ValueError(f"没有可用的试停轨迹。{reason}")


def measure(
    file: Path, profile: tuple, row: dict, fk: pose.FollowerFK, *, trial_speed: float | None = None
) -> Trial:
    """直接读取静止反馈、原图和尺量。每次重新拟合并检查两处独立触顶记录。"""
    paths = read_json(file)
    park_rows = [json.loads(r) for r in Path(paths["park"]).read_text().splitlines()]
    return fit_trial(paths, park_rows, profile, row, fk, trial_speed=trial_speed)


def fit_trial(
    paths: dict,
    park_rows: list[dict],
    profile: tuple,
    row: dict,
    fk: pose.FollowerFK,
    *,
    trial_speed: float | None = None,
) -> Trial:
    """复用同机触点与本次停放反馈。多块场景由 pick 另行检测和锁定。"""
    _, cfg, intr, key = profile
    if (
        paths.get("purpose") != "local_contact_trial"
        or paths["setup_id"] != cfg["setup_id"]
        or cfg["block_top_height_mm"] != SIDE_MM
        or cfg["printed_center_distance_mm"] != 44
        or row["source"] != "follower"
        or row["outside_model"]
        or row["model_sha256"] != fk.model_sha256
    ):
        raise ValueError("试停轮次、从臂或几何不匹配")

    def state(observation: dict) -> np.ndarray:
        if observation["outside_model"] or any(observation[k] != row[k] for k in pose.IDENTITY):
            raise ValueError("实测数据与从臂、校准或模型不匹配")
        return numbers(observation["state"], (6,), "实测六轴")

    def stable(samples: list[dict]) -> np.ndarray:
        pose.check_still(samples)
        return np.median([state(sample) for sample in samples], axis=0)

    def image(name: str) -> np.ndarray:
        frame = cv2.imread(name)
        if frame is None or frame.shape != (480, 640, 3):
            raise ValueError("缺少主摄原图")
        return frame

    spans = [read_json(Path(f)) for f in paths["spans"]]
    shift = elbow_offset(np.array([[stable(r["rows"])[2], r["distance_mm"]] for r in spans]))
    arm = (
        ServoArm(fk, shift, trial_speed)
        if isinstance(fk, JawFK)
        else Arm(fk, TIPS, shift, trial_speed=trial_speed)
    )
    board = visual.solve(visual.detect(image(paths["board"]), intr), intr)
    points = [read_json(Path(f)) for f in paths["points"]]
    ids = ["Q03", "Q01", "Q02", "Q05", "Q04", "Q03"]
    if [p["point"] for p in points] != ids or board["rms_px"] > 1:
        raise ValueError("触点顺序或主摄五圆拟合有误")
    for point in points:
        name = point["point"]
        uv = np.array(point["reference"]["observed_uv_px"][name])
        if point["K_sha256"] != key or np.linalg.norm(uv - board["observed_uv_px"][name]) > 2:
            raise ValueError("触点与主摄原图不属于同一次板位")
    coords = np.array([board["board_points_mm"][name][:2] for name in ids])
    tips = np.array([arm.forward(state(p["row"]), check=False)[0] for p in points])
    matrix, errors = align(coords, tips)
    matrix = matrix @ np.asarray(board["T_board_from_camera"])
    matrix[:3, 3] /= 1000
    k = Intrinsics(
        cfg["setup_id"],
        cfg["camera_device"],
        "real",
        np.asarray(intr["camera_matrix"]),
        np.asarray(intr["distortion_coefficients"]),
        tuple(cfg["image_size"]),
    )
    camera = TopCalibration(k, matrix, np.array([0, 0, 1]), TABLE_Z / 1000, None)
    checks = []
    anchors = []
    for test in paths["contacts"]:
        actual = arm.forward(state(read_json(Path(test["touch"]))["row"]), check=False)[0]
        xy = np.array([detect(camera, image(f)).top_mm[:2] for f in test["images"]])
        if xy.shape != (2, 2) or np.linalg.norm(xy[0] - xy[1]) > 3 or abs(actual[2] - TABLE_Z - SIDE_MM) > 10:
            raise ValueError("触顶前后方块移位或触点高度异常")
        checks.extend(np.linalg.norm(xy - actual[:2], axis=1))
        anchors.append(actual[:2])
    if len(anchors) != 2 or np.linalg.norm(anchors[0] - anchors[1]) < 5 or max(checks) > 5:
        raise ValueError("两处独立方块触顶对照未通过")
    parked = stable(park_rows)
    start_rows = [json.loads(r) for r in Path(paths["start"]).read_text().splitlines()]
    ready = stable(start_rows)
    contact = paths.get("park_reference") == "observed_table_contact"
    if contact and any(r.get("purpose") != "observed_table_contact" for r in park_rows):
        raise ValueError("未找到本次指尖触桌记录")
    park_height = arm.forward(parked, require_down=False)[:, 2].min() - TABLE_Z
    if park_height < -5:
        raise ValueError(f"停放指尖估计低于桌面 {-park_height:.1f} mm，超出触桌误差")
    ready_height = arm.forward(ready, require_down=not paths.get("custom_start"))[:, 2].min() - TABLE_Z
    if paths.get("custom_start"):
        if len(start_rows) < PARK_SAMPLES or any(r.get("purpose") != "hover_ready" for r in start_rows):
            raise ValueError("请使用 --save-start 保存的同机起点")
        if ready_height < 20:
            raise ValueError(f"示教起点最低指尖离桌 {ready_height:.1f} mm，要求至少 20 mm")
    elif abs(ready_height - 40) > 5:
        raise ValueError("40 mm 起点实测高度不符")
    print(
        f"触点水平差最大 {max(errors):.1f} mm，独立方块对照最大 {max(checks):.1f} mm，J3 模型修正 {shift:.2f}°"
    )
    scene_cube = None
    if paths.get("park_reference") == "session_park" or "scene_images" in paths:
        purpose = "observed_table_contact" if contact else "session_park"
        if (
            paths.get("intrinsics_sha256") != key
            or paths.get("park_reference") != purpose
            or len(park_rows) < PARK_SAMPLES
            or any(r.get("purpose") != purpose for r in park_rows)
            or len(set(paths.get("scene_images", []))) != FRAMES
        ):
            raise ValueError("本次换位需要同机的关节记录和六张主摄原图")
        scene_cube = locate(camera, [image(f) for f in paths["scene_images"]])
        print("本次换位原图方块顶心", scene_cube.pixel.round(1), "已绑定同次停放关节")
    return Trial(
        hover.Setup(camera, arm, None), parked, ready, np.vstack((tips[:, :2], anchors)), contact, scene_cube
    )


def fixed_reference(file: Path, profile: tuple) -> dict:
    """只继承同机固定测量。其他轮次的停放姿态、方块和规划结果不参与本次测试。"""
    if not file.is_file():
        raise ValueError(f"未找到本机实测索引 {file}，可用 --measurements 指定同机 measurements.json")
    data = read_json(file)
    if (
        data.get("purpose") != "local_contact_trial"
        or data.get("setup_id") != profile[1]["setup_id"]
        or data.get("intrinsics_sha256", profile[3]) != profile[3]
    ):
        raise ValueError("本机接触对照与主摄轮次不匹配")
    keys = ("purpose", "setup_id", "spans", "points", "board", "contacts", "start")
    return {k: data[k] for k in keys} | {"custom_start": data.get("custom_start", False)}


def sample_pose(
    bus: SerialMotorsBus,
    fk: pose.FollowerFK,
    arm_id: str,
    servo_digest: str,
    profile: tuple | None = None,
    *,
    turns: WristTurns | None = None,
) -> tuple[list[dict], list[np.ndarray]]:
    """只读卸力反馈。记录新示教点时不依赖相机，预演时在静止窗口中途取景。"""
    from . import teleop_guard

    try:
        hover.sample(bus)
    except teleop_guard.PositionRangeError as exc:
        if turns is None:
            raise
        turns.inspect(bus, exc)
    rows = []
    frames = []
    for i in range(PARK_SAMPLES):
        if profile is not None and i == PARK_SAMPLES // 2:
            frames = hover.capture(profile)
        if turns is not None and turns.offsets:
            raw = turns.read(bus)
            preview = turns.planned(raw)
        else:
            raw = preview = teleop_guard._positions(bus, follower=True, torque=0)
        units = teleop_guard._units(bus, preview)
        row = fk.compute(
            [units[n] for n in JOINTS],
            source="follower",
            arm_id=arm_id,
            servo_calibration_sha256=servo_digest,
            t_state_ns=time.perf_counter_ns(),
        )
        row.update(
            follower_raw=raw,
            recorded_at=datetime.now().astimezone().isoformat(),
            purpose="session_park" if profile is not None else "hover_ready",
            allowed_for_motion=False,
        )
        if preview != raw:
            row.update(preview_raw=preview, wrist_turn_pending=True)
        rows.append(row)
        time.sleep(0.025)
    pose.check_still(rows)
    if np.ptp([r["state"][5] for r in rows]) > 1:
        raise ValueError("J6 开度变化超过 1 个百分点，请保持当前开度")
    return rows, frames


def save_rows(samples: Path, rows: list[dict]) -> None:
    samples.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with samples.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def capture_session(
    bus: SerialMotorsBus,
    profile: tuple,
    fk: pose.FollowerFK,
    arm_id: str,
    servo_digest: str,
    reference: dict,
    *,
    turns: WristTurns | None = None,
) -> tuple[Path, dict]:
    rows, frames = sample_pose(bus, fk, arm_id, servo_digest, profile, turns=turns)
    if len(frames) != FRAMES:
        raise ValueError("需要六张主摄原图")
    folder = Path.home() / "dualarmlab-logs" / "hover" / stamp()
    folder.mkdir(mode=0o700, parents=True)
    print("本轮记录", folder, flush=True)
    samples = folder / "samples.jsonl"
    save_rows(samples, rows)
    images = []
    for i, frame in enumerate(frames):
        name = str(folder / f"top{i:02d}.png")
        if not cv2.imwrite(name, frame):
            raise OSError("主摄原图保存失败")
        images.append(name)
    data = dict(
        reference,
        park=str(samples),
        park_reference="session_park",
        scene_images=images,
        intrinsics_sha256=profile[3],
    )
    file = folder / "measurements.json"
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return file, rows[-1]


def run(args: argparse.Namespace) -> None:
    from . import devices, executor, teleop_guard
    from .wrist_turns import WristTurns

    cfg = devices.load_config()
    arm = devices.one_arm(cfg, "follower")
    servo_digest = digest(devices.calibration_path(arm))
    if args.save_start:
        destination = args.save_start.expanduser().resolve()
        if destination.exists():
            raise ValueError(f"起点文件已存在，请换一个文件名。{destination}")
        with devices.open_follower(cfg) as follower:
            rows, _ = sample_pose(follower.bus, ServoFK(follower.bus), arm.robot.id, servo_digest)
        save_rows(destination, rows)
        print("已只读保存起点", destination, "使用时按当前开度复核朝向和净空。")
        return
    profile = visual.calibration("top", args.round)
    file = (args.measurements or visual.ROOT / "data" / "hover_trial.json").expanduser()
    reference = fixed_reference(file, profile) if args.resample is not None else None
    if args.start and reference is not None:
        reference.update(start=str(args.start.expanduser().resolve()), custom_start=True)
    if reference is not None:
        print("本次示教起点", reference["start"])
    turns = WristTurns()
    with devices.open_follower(cfg) as follower:
        fk = ServoFK(follower.bus)
        if reference is not None:
            print("请保持空爪和从臂静止，手离开运动区。正在只读采集关节和主摄画面。", flush=True)
            file, row = capture_session(
                follower.bus, profile, fk, arm.robot.id, servo_digest, reference, turns=turns
            )
            raw = turns.planned(row["follower_raw"])
            trial = measure(file, profile, row, fk, trial_speed=args.resample)
            if trial.scene_cube is None:
                raise ValueError("缺少本轮主摄原图")
            cube = trial.scene_cube
            low = trial.setup.arm.forward(trial.parked, require_down=False)[:, 2].min() - TABLE_Z
            trial.table_contact = bool(abs(low) <= 5)
            print(f"起步最低指尖估计离桌 {low:.1f} mm，保持 J6 当前开度 {row['state'][5]:.1f}%")
        else:
            raw = hover.sample(follower.bus)
            state = teleop_guard._units(follower.bus, raw)
            row = fk.compute(
                [state[n] for n in JOINTS],
                source="follower",
                arm_id=arm.robot.id,
                servo_calibration_sha256=servo_digest,
            )
            trial = measure(file, profile, row, fk, trial_speed=1.0 if args.faster else None)
            cube = locate(trial.setup.camera, hover.capture(profile))
        print(f"主摄顶心 {cube.pixel.round(1)}，估计底座坐标 {cube.top_mm.round(1)} mm")
        path = trial.plan(row["state"], cube, start_only=args.start_only)
        requests = path.round_trip(to_start=True) if args.return_to_start else path.one_way()
        executor._check_sequence(
            follower.bus,
            [action_request(q.tolist()) for q in requests],
            raw,
            tracking=executor.HoldTracking.for_trial(follower.bus, trial.setup.arm.speed_deg_s),
        )
        duration = (len(path.outbound) - 1) / FPS
        total = (len(requests) - FPS - 1) / FPS
        robot = trial.setup.arm
        j1 = path.outbound[:, 0]
        print(
            f"底座 J1 从 {j1[0]:.1f}° 转到示教起点 {trial.ready[0]:.1f}°，全程范围 {j1.min():.1f}° 至 {j1.max():.1f}°"
        )
        print(f"本轮速度上限 {robot.speed_deg_s:g}°/秒、{robot.speed_mm_s:g} mm/秒")
        if reference is not None:
            preview = {
                "status": "preview_only",
                "allowed_for_motion": False,
                "wrist_turn_pending": bool(turns.offsets),
                "assumes_table_contact": path.contact_z_mm is not None,
                "start_only": args.start_only,
                "return_to_start": args.return_to_start,
                "start_file": reference["start"],
                "servo_limits_deg": robot.limits.tolist(),
                "gripper_percent": float(path.outbound[0, 5]),
                "cube_mm": cube.top_mm.tolist(),
                "cube_pixel": cube.pixel.tolist(),
                # 接触点用于拟合和复核。距离只留给离线误差分析，不限制目标。
                "nearest_contact_mm": float(np.linalg.norm(trial.anchors - cube.top_mm[:2], axis=1).min()),
                "j1_range_deg": [float(j1.min()), float(j1.max())],
                "speed_deg_s": robot.speed_deg_s,
                "speed_mm_s": robot.speed_mm_s,
                "outbound_seconds": duration,
                "seconds_to_final_pose": total,
                "hover_pause_seconds": HOLD_FRAMES / FPS if args.return_to_start else None,
                "ready_index": path.ready_index,
                "target_mm": path.tips_mm[-1].mean(0).tolist(),
                "final_joints": requests[-1].tolist(),
            }
            (file.parent / "preview.json").write_text(
                json.dumps(preview, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        if args.start_only:
            print(f"本次只到示教起点，约 {duration:.1f} 秒。保持当前开度，不去方块。")
        else:
            print(
                f"经过示教起点，约 {duration:.1f} 秒到顶面上方 "
                f"{path.tips_mm[-1, :, 2].mean() - cube.top_mm[2]:.1f} mm（指尖中点规划值）。"
            )
            if args.return_to_start:
                print(f"悬停 {HOLD_FRAMES / FPS:g} 秒后沿接近段返回，预计共 {total:.1f} 秒到示教起点并保持。")
            else:
                print("在方块上方保持，不回程。")
        print("预计 J1–J5 终点", requests[-1, :5].round(1), "°")
        if not args.execute:
            print(
                "路线试算通过，仍有腕部跨圈，未清圈、未上力。" if turns.offsets else "只读预检通过，未上力。"
            )
            return
        hover._confirm_and_follow(
            follower,
            raw,
            trial.setup,
            cube,
            path,
            profile,
            trial_check=trial.check,
            hold=True,
            start_only=args.start_only,
            return_to_start=args.return_to_start,
            log_directory=file.parent if reference is not None else None,
            turns=turns,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--measurements", type=Path, help="本机接触、轴距、停放和起点原始数据索引")
    parser.add_argument("--round", type=int, default=1)
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--start-only", action="store_true", help="只到示教起点并保持")
    route.add_argument("--return-to-start", action="store_true", help="悬停 3 秒后返回本次示教起点并保持")
    parser.add_argument("--start", type=Path, help="指定 --save-start 另存的示教起点")
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--faster", action="store_true", help="仅本次规划速度上限调到 20°/秒、50 mm/秒")
    speed.add_argument(
        "--resample",
        type=float,
        choices=tuple(HOVER_TRIAL_SPEEDS),
        help="重新采集本轮停放与主摄原图，指定相对 20°/秒、50 mm/秒的倍率",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-start", type=Path, help="仅记录当前从臂关节，保存为新起点")
    mode.add_argument("--execute", action="store_true", help="只在现场终端确认后执行一次并保持")
    args = parser.parse_args()
    if args.save_start and (args.start_only or args.start or args.return_to_start):
        parser.error("--save-start 不能同时选择或前往起点")
    if args.start and args.resample is None:
        parser.error("--start 需要使用 so101.py hover 重新采样")
    if args.resample is None and args.measurements is None and not args.save_start:
        parser.error("请指定 --measurements 或通过 so101.py hover 重新采样")
    try:
        run(args)
    except KeyboardInterrupt:
        parser.exit(130, "已中止，注意从臂卸力。\n")
    except (ValueError, KeyError, RuntimeError, OSError, EOFError, cv2.error) as exc:
        parser.exit(1, f"试停已停止。{exc}\n")


if __name__ == "__main__":
    main()
