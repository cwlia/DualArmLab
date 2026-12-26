"""so101.py pick 入口。离线演练、主摄选块、实机预演与上力执行严格分流。"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .. import hover, hover_trial, joint_ranges, rollout
from ..calibration import core, visual
from ..interface import FPS, IMAGE_SHAPE, MODEL_INTERFACE, PICK_TASK, action_request, read_json
from .demo import Demo, projection
from .plan import Planner, Route, rank
from .policy import ACT, Scripted
from .scene import Scene, annotate, observe
from .task import Options, Task

if TYPE_CHECKING:
    from argparse import Namespace

    from lerobot.inference.sync import SyncInferenceEngine

    from ..vision_calibration import TopCalibration


def _json(path: Path, record: dict) -> None:
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _selection(
    camera: TopCalibration,
    frames: list[np.ndarray],
    height: float,
    options: Options,
    folder: Path,
    *,
    snapshot: bool = False,
) -> Scene:
    """正式识别失败时，给选块页留下一张诊断图。估计值不进入规划。"""
    try:
        scene = observe(camera, frames, height, snapshot=snapshot, until=options.until)
        if options.until == "place":
            if scene.rim is None:
                raise ValueError("未定位到白框，请露出框口四边")
            scene.require_resolved()
        return scene
    except ValueError as error:
        if options.until != "place":
            raise
        try:
            from ..box_check import panel, review

            view, info = review(camera, frames, height, coordinate_frame="base")
            info["selection_error"] = str(error)
            info["allowed_for_motion"] = False
            reason = (
                "框内存在未确认的占用，请分开贴靠方块并移除遮挡。" if "不明占用" in str(error) else str(error)
            )
            marked = panel(view, info, reason, mode="diagnostic")
            if not cv2.imwrite(str(folder / "selection.png"), marked):
                raise OSError("保存复核图失败")
            _json(folder / "selection_review.json", info)
            print("选块未通过，仅供复核", folder / "selection.png")
        except (ImportError, OSError, ValueError, cv2.error) as diagnostic:
            print("未生成复核图", diagnostic)
        raise


def _preview(
    planner: Planner,
    camera: TopCalibration,
    state: np.ndarray,
    scene: Scene,
    image: np.ndarray,
    options: Options,
    folder: Path | None,
    contact_z: float | None = None,
    *,
    wrist_turn_pending: bool = False,
) -> Route:
    start = planner.arm.forward(state, require_down=False).mean(axis=0)
    if scene.rim is None and options.until != "place":
        print(f"主摄识别 {len(scene.outside)} 块。本轮不投放，无需白框，请确认目标在空桌面上。")
    else:
        print(f"主摄识别框外 {len(scene.outside)} 块，{scene.inside_label}。")
    print(f"本轮规划上限 {planner.arm.speed_deg_s:g}°/秒、{planner.arm.speed_mm_s:g} mm/秒。")
    scores = []
    for cube, score, gap in rank(scene, start[:2]):
        i = scene.number(cube)
        gap_text = f"附近中心距或框边距 {gap:.1f} mm" if np.isfinite(gap) else "无邻块或白框"
        print(f"  #{i}  顶心 {cube.top_mm.round(1)} mm  得分 {score:.3f}  {gap_text}")
        scores.append(
            {
                "id": i,
                "pixel": cube.pixel.tolist(),
                "cube_mm": cube.top_mm.tolist(),
                "score": score,
                "gap_mm": gap if np.isfinite(gap) else None,
                "fit_px": float(cube.fit_px),
            }
        )
    if scene.rim:
        print(f"框口中心 XY {scene.rim.xy.mean(axis=0).round(1)} mm，框沿标称高 {scene.rim.height_mm:g} mm。")
    route = None
    preview = {
        "wrist_turn_pending": wrist_turn_pending,
        "allowed_for_motion": False,
        "candidates": scores,
        "inside_confirmed": len(scene.inside),
        "inside_unresolved": [asdict(region) for region in scene.unresolved],
        "camera": camera.intrinsics.calibration_id,
        "options": asdict(options),
        "speed_deg_s": planner.arm.speed_deg_s,
        "speed_mm_s": planner.arm.speed_mm_s,
        "start": state.tolist(),
        "opening": planner.opening,
        "rim_mm": scene.rim.xy.tolist() if scene.rim else None,
    }
    slot = None
    rejected: dict[int, str] = {}
    try:
        if len(scene.outside) < options.blocks:
            raise ValueError("画面中可确认的框外方块少于请求数量")
        route = planner.choose(state, scene, options.until, contact_z=contact_z, rejected=rejected)
        if route.slot is not None:
            slot = projection(camera, np.r_[route.slot, hover_trial.TABLE_Z + scene.rim.height_mm])[0]
        preview.update(
            selected_id=scene.number(route.target),
            selected_px=route.target.pixel.tolist(),
            target_mm=route.target.top_mm.tolist(),
            release_xy_mm=route.slot.tolist() if route.slot is not None else None,
            segments=[
                {"phase": p.phase, "frames": len(p.q), "end_geometry": p.end.tolist()} for p in route.paths
            ],
        )
        print(
            f"锁定 #{scene.number(route.target)} 顶心像素 {route.target.pixel.round(1)}，张爪 {planner.opening:g}%。"
            f"首块参考路线 {' → '.join(p.phase for p in route.paths)}。"
        )
        if route.slot is not None:
            print(f"预计投放 XY {route.slot.round(1)} mm，到 H 后复核。")
        return route
    except ValueError as exc:
        preview["error"] = str(exc)
        raise
    finally:
        available = 0
        for score_row in scores:
            number = score_row["id"]
            if number in rejected:
                score_row.update(status="rejected", reason=rejected[number])
                print(f"  跳过 #{number}  {rejected[number]}")
            elif route is not None:
                score_row["status"] = "selected" if number == preview["selected_id"] else "alternative"
                available += 1
            else:
                score_row["status"] = "not_evaluated"
        preview["available_first_targets"] = available
        if route and available < options.blocks:
            print(
                f"提示：当前只有 {available} 块可作首选，计划处理 {options.blocks} 块。每次入框后会重新规划。"
            )
        if folder:
            marked = annotate(image, scene, scores, target=route.target if route else None, slot=slot)
            if not cv2.imwrite(str(folder / "selection.png"), marked):
                raise OSError("无法写入选块图")
            _json(folder / "preview.json", preview)
            print("查看标记图", folder / "selection.png", flush=True)


def _demo(args: Namespace, options: Options, folder: Path | None) -> None:
    demo = Demo(options.blocks, args.scenario, args.opening, args.speed)
    task = Task(demo, demo.planner, Scripted(), options)
    print("离线合成演练，不打开设备。")
    completed = False
    failure = None
    try:
        scene = demo.scan(options.until)
        route = _preview(demo.planner, demo.camera, task.command, scene, demo.view().top, options, folder)
        task.run(scene, route)
        completed = True
    except (ValueError, RuntimeError, OSError, KeyboardInterrupt) as exc:
        failure = str(exc) or type(exc).__name__
        raise
    finally:
        print("演练统计", asdict(task.counts))
        if folder:
            _json(
                folder / "demo.json",
                {
                    "source": "synthetic",
                    "scenario": args.scenario,
                    "options": asdict(options),
                    "session_completed": completed,
                    "task_error": failure,
                    "events": demo.events,
                    "counts": asdict(task.counts),
                    "allowed_for_motion": False,
                },
            )
            cv2.imwrite(str(folder / "final.png"), demo.view().top)


def _scan(
    args: Namespace, options: Options, folder: Path, profile: tuple, ref: dict, rim_height: float
) -> None:
    """只从同机保存的高位起点试算，不读取实时关节。"""
    from .. import devices

    rows = [json.loads(line) for line in Path(ref["start"]).read_text(encoding="utf-8").splitlines()]
    servo_path = devices.calibration_path(devices.one_arm(devices.load_config(), "follower"))
    if not rows or rows[0]["servo_calibration_sha256"] != core.digest(servo_path):
        raise ValueError("保存的起点与本机舵机标定不符")
    servo = read_json(servo_path)
    fk = hover_trial.JawFK()
    # 仅用于本机 STS3215 离线排序，真机始终由 ServoFK 读回并核验。
    bounds = joint_ranges.calibration_ranges(servo, include_gripper=True)
    lo, hi = bounds.pop()
    fk.jaw_travel_deg = joint_ranges.travel_degrees(lo, hi)
    fk.limits = {name: np.asarray(pair) for name, pair in joint_ranges.calibrated_limits(bounds).items()}
    trial = hover_trial.fit_trial(ref, rows, profile, rows[0], fk, trial_speed=args.speed)
    if args.image:
        im = cv2.imread(str(args.image.expanduser()))
        if im is None:
            raise ValueError("无法读取离线图片")
        frames = [im]
        print("单帧离线复盘，不打开相机或串口。")
    else:
        frames = hover.capture(profile)
    scene = _selection(trial.setup.camera, frames, rim_height, options, folder, snapshot=bool(args.image))
    planner = Planner(trial.setup.arm, trial.ready, args.opening)
    _preview(planner, trial.setup.camera, trial.ready, scene, frames[-1], options, folder)
    print("仅从示教起点试算，未读取当前从臂。")


def _engine(args: Namespace, stack: ExitStack) -> SyncInferenceEngine:
    path = args.policy.expanduser().resolve()
    contract = path / MODEL_INTERFACE
    if not contract.is_file() or read_json(contract).get("training_tasks") != [PICK_TASK]:
        raise ValueError("需要抓取专项权重与对应的 dualarmlab_interface.json，训练任务必须为 S 至 H")
    engine = rollout.load_policy(path, args.device)
    engine.start()
    stack.callback(engine.stop)
    return engine


def _evaluate(args: Namespace, folder: Path) -> None:
    from .evaluate import compare, compare_all

    root = args.root.expanduser().resolve()
    with ExitStack() as stack:
        engine = _engine(args, stack)
        rollout.smoke_test(engine, 3)
        if args.all_episodes:
            result = compare_all(engine, root, args.limit)
            scope = f"全部 {len(result['episodes'])} 集"
        else:
            result = compare(engine, root, args.episode, args.limit)
            scope = f"第 {args.episode} 集"
    result.update(
        dataset_root=str(root),
        policy=str(args.policy.expanduser().resolve()),
        device=args.device,
        limit=args.limit,
    )
    _json(folder / "evaluation.json", result)
    print(
        f"{scope} {result['frames']} 帧，J1–J5 各轴平均绝对误差（度）、J6（百分点）",
        np.round(result["mae"], 3),
        f"推理 P95 {result['p95_ms']:.1f} ms，基础范围越界 {result['invalid']} 帧。",
    )
    print("离线对照基于记录的状态，不能据此推断抓取成功率。", folder / "evaluation.json")
    if result["invalid"]:
        raise ValueError("ACT 有越界预测，详见离线报告")


def _hardware(
    args: Namespace, options: Options, folder: Path, profile: tuple, ref: dict, rim_height: float
) -> None:
    from .. import devices, executor, record_video
    from ..wrist_turns import WristTurns
    from . import live

    cfg = devices.load_config()
    arm = devices.one_arm(cfg, "follower")
    _, setup, intr, _ = profile
    specs = record_video.camera_specs(devices.CONFIG)
    if any((cam.height, cam.width, cam.fps) != (*IMAGE_SHAPE[:2], FPS) for cam in specs.values()):
        raise ValueError("要求双摄 640×480、30 FPS")
    device, _ = visual.live_camera(setup, intr)
    if (
        Path(device).resolve() != Path(f"/dev/video{specs['top'].index_or_path}")
        or specs["top"].fourcc != setup["fourcc"]
    ):
        raise ValueError("主摄设备或格式与标定轮次不匹配")
    with ExitStack() as stack:
        driver = Scripted()
        aligned = None
        if args.mode == "run" and args.policy:
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="act"))
            if (args.policy.expanduser() / "aligned.json").is_file():
                from .aligned import load_aligned

                aligned = load_aligned(args.policy.expanduser().resolve(), args.device, worker)
                driver = aligned
            else:
                engine = _engine(args, stack)
                worker.submit(rollout.smoke_test, engine, 3).result()
                driver = ACT(engine, worker)
        cameras = stack.enter_context(record_video.open_cameras(specs))
        follower = stack.enter_context(devices.open_follower(cfg))
        fk = hover_trial.ServoFK(follower.bus)
        turns = WristTurns()
        rows, _ = hover_trial.sample_pose(
            follower.bus, fk, arm.robot.id, core.digest(devices.calibration_path(arm)), turns=turns
        )
        for row in rows:
            row["purpose"] = "pick_park"
        hover_trial.save_rows(folder / "samples.jsonl", rows)
        trial = hover_trial.fit_trial(ref, rows, profile, rows[-1], fk, trial_speed=args.speed)
        state = np.array(rows[-1]["state"])
        raw = turns.planned(rows[-1]["follower_raw"])
        robot = trial.setup.arm
        if aligned is not None:
            aligned.bind(robot, rows[-1], trial.setup.camera.intrinsics.calibration_id, args.opening)
        height = float(robot.forward(state, require_down=False)[:, 2].min())
        contact_z = height if abs(height - hover_trial.TABLE_Z) <= 5 else None
        if contact_z is not None:
            print("最低指尖接近桌面。执行口令同时确认当前空爪轻触裸桌面。")
        frames = live.fresh_frames(cameras)
        scene = _selection(trial.setup.camera, frames, rim_height, options, folder)
        planner = Planner(robot, trial.ready, args.opening)
        route = _preview(
            planner,
            trial.setup.camera,
            state,
            scene,
            frames[-1],
            options,
            folder,
            contact_z,
            wrist_turn_pending=bool(turns.offsets),
        )
        tracking = executor.HoldTracking.for_trial(follower.bus, robot.speed_deg_s, pick=True)
        executor._check_sequence(
            follower.bus,
            [action_request(q.tolist()) for p in route.paths for q in p.q],
            raw,
            tracking=tracking,
        )
        if args.mode == "preview":
            print(
                "路线试算通过，仍有腕部跨圈，未清圈、未上力。" if turns.offsets else "预检通过，六轴未上力。"
            )
            return
        live.execute(
            follower,
            cameras,
            trial,
            planner,
            scene,
            route,
            driver,
            options,
            raw,
            rim_height,
            folder,
            args.policy,
            turns=turns,
        )


def run(args: Namespace) -> None:
    if args.mode == "run" and (not args.execute or not sys.stdin.isatty()):
        raise ValueError("只能在交互终端明确 --execute 后上力")
    if args.mode == "evaluate":
        _evaluate(args, _output(args))
        return
    options = Options(
        args.until,
        getattr(args, "blocks", 1),
        getattr(args, "retries", 0),
        getattr(args, "seconds", 25),
        refine_s=getattr(args, "refine_s", False),
    )
    if args.speed is None:
        args.speed = 1.0 if options.refined_grasp or getattr(args, "policy", None) else 2.0
    if options.refined_grasp and (args.speed != 1.0 or args.opening != 20.0):
        raise ValueError("闭环抓取预检与执行均需 1 倍速和 20% 张爪")
    if options.refined_grasp and args.mode != "preview":
        if args.mode != "run" or not args.policy or not (args.policy.expanduser() / "aligned.json").is_file():
            raise ValueError("闭环抓取需指定本地增量 ACT 策略，禁止使用脚本替身")
    if not 16 <= args.opening <= 26:
        raise ValueError("预张开度只能在 16 至 26%")
    if args.mode == "demo" and args.output is None:
        _demo(args, options, None)
        return
    folder = _output(args)
    if args.mode == "demo":
        _demo(args, options, folder)
        return
    profile = visual.calibration("top", args.round)
    ref = hover_trial.fixed_reference(
        (args.measurements or visual.ROOT / "data" / "hover_trial.json").expanduser(), profile
    )
    if args.start:
        ref.update(start=str(args.start.expanduser().resolve()), custom_start=True)
    rim_height = float(profile[1]["box_rim_height_mm"])
    if not 20 <= rim_height <= 55:
        raise ValueError("本工位白框沿高度配置异常")
    if args.mode == "scan":
        _scan(args, options, folder, profile, ref, rim_height)
    else:
        _hardware(args, options, folder, profile, ref, rim_height)


def _output(args: Namespace) -> Path:
    folder = (args.output or Path.home() / "dualarmlab-logs" / "pick" / core.stamp()).expanduser().resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("本轮记录", folder)
    return folder
