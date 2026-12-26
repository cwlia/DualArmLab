"""Dedicated local terminal. No command-line drive switch, remote input or automatic retries."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from auto_control import CONFIG, LOGS, SLOT_PLACES, SLOT_SCANS, TIMEOUT, read, write

LAB = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(LAB), str(LAB / "src")]


class Panel:
    def __init__(self, root: Path):
        self.root = root
        self.folder = None
        self.job = self.history = ""
        self.power_possible = False
        self.slots = self.confirmed = self.unverified = 0

    def check(self):
        if (self.root / "stop").exists():
            raise ValueError("已请求停止")
        try:
            last_seen = (self.root / "heartbeat").stat().st_mtime
        except OSError as exc:
            raise ValueError("抓取页面已失联") from exc
        if not 0 <= time.time() - last_seen < TIMEOUT:
            raise ValueError("抓取页面已失联")

    def notify(self, state, detail, phase="", *, modes=(), done=False):
        if state in ("running", "holding") and phase != "recheck":
            self.power_possible = True
        if self.slots and state in ("running", "confirm", "holding"):
            self.confirmed += phase == "placed"
            self.unverified += phase == "placement_unverified"
            detail = f"{detail}\n计划 {self.slots} 块 · 已确认 {self.confirmed} · 待核对 {self.unverified}"
        write(self.root / "state.json", dict(
            state=state, detail=detail, phase=phase, modes=modes, job=self.job, done=done,
            folder=str(self.folder or LOGS), history=self.history,
        ))

    def record(self, detail):
        write(self.folder / "panel.json", {"detail": detail, "allowed_for_motion": False})
        self.history = self.folder.name

    def command(self):
        path = self.root / "command.json"
        while True:
            self.check()
            if path.is_file():
                item = read(path)
                path.unlink()
                if item.get("job") and item["job"] != self.job:
                    self.job = item["job"]
                    return item["action"]
            time.sleep(0.08)


def images(panel, cameras, finished):
    import cv2
    from scripts.DualArmLab.pick.live import snapshot

    while not finished.wait(0.12):
        try:
            view = snapshot(cameras)
            age = time.perf_counter_ns() - min(view.top_ns, view.wrist_ns)
            if not 0 <= age < 300_000_000:
                continue
            for name in ("top", "wrist"):
                ok, buf = cv2.imencode(".jpg", getattr(view, name)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84])
                if ok:
                    write(panel.root / f"{name}.jpg", buf.tobytes())
        except (ValueError, OSError, cv2.error):
            # Live motion uses its own freshness checks, never these display copies.
            continue


def station(config):
    from scripts.DualArmLab import hover_trial, hover_vision
    from scripts.DualArmLab.calibration import core, visual
    from scripts.DualArmLab.pick import aligned, scene

    root = Path(config["folder"])
    visual.ROOT = root
    profile = visual.calibration("top", config["calibration_round"])
    ref = hover_trial.fixed_reference(root / "data/hover_trial.json", profile)
    policy = root / "policy"
    if core.digest(policy / "aligned.json") != config["policy_sha256"]:
        raise ValueError("模型包已变化，请核对工位配置")
    spec = aligned.check_package(policy)
    if (spec["camera_id"] != config["calibration"] or ref["setup_id"] != spec["camera_id"]
            or "frame_shift_mm" in spec or "controller_table_mm" in spec):
        raise ValueError("需要与本机标定匹配的原版 0704 模型")
    fit = config.get("fit_px", 1.25)
    if fit not in (1.25, 1.5):
        raise ValueError("不支持的主摄轮廓容差")
    # This worker owns one station. The calibration routines retain their original threshold.
    scene.candidates = partial(hover_vision.candidates, max_fit_px=fit)
    height = float(profile[1]["box_rim_height_mm"])
    if not 20 <= height <= 55:
        raise ValueError("盒沿高度配置异常")
    return profile, ref, policy, spec, height


def hardware(config, profile):
    from scripts.DualArmLab import devices, record_video
    from scripts.DualArmLab.calibration import visual
    from scripts.DualArmLab.interface import FPS, IMAGE_SHAPE

    cfg = devices.load_config()
    arm = devices.one_arm(cfg, "follower")
    port = Path("/dev/serial/by-id") / config["follower"]
    if not port.is_char_device() or port.resolve() != Path(arm.robot.port).resolve():
        raise ValueError("未找到工位从臂或从臂端口不一致")
    specs = record_video.camera_specs(devices.CONFIG)
    device, _ = visual.live_camera(profile[1], profile[2])
    for key in ("top", "wrist"):
        cam = specs[key]
        expected = Path("/dev/v4l/by-id") / config[key]
        if not expected.is_char_device() or expected.resolve() != Path(f"/dev/video{cam.index_or_path}"):
            raise ValueError(f"请核对 {key} 相机设备")
        if (cam.height, cam.width, cam.fps) != (*IMAGE_SHAPE[:2], FPS):
            raise ValueError("要求双摄 640×480、30 FPS")
    if Path(device).resolve() != Path(f"/dev/video{specs['top'].index_or_path}") or specs["top"].fourcc != profile[1]["fourcc"]:
        raise ValueError("主摄与标定不匹配")
    return cfg, arm, specs


def compare(reference, now):
    if not reference or reference["camera"] != now["camera"]:
        raise ValueError("请先重新识别本轮工位")
    old, new = reference["options"], now["options"]
    if old.get("act_slots") or new.get("act_slots"):
        if old != new or new["until"] != "place":
            raise ValueError("空位取放任务已变化，请重新识别")
        from scripts.DualArmLab.pick.orientation import check_yaws

        check_yaws(reference.get("target_yaw_deg"), now.get("target_yaw_deg"))
        # Scores and numbering can change between previews. Match the physical blocks instead.
        remaining = [c["cube_mm"] for c in now["candidates"]]
        if len(remaining) != len(reference["candidates"]) or len(remaining) < new["blocks"]:
            raise ValueError("盒外方块数量变化，请重新识别")
        for candidate in reference["candidates"]:
            hits = [p for p in remaining if math.dist(candidate["cube_mm"], p) <= 2]
            if len(hits) != 1:
                raise ValueError("盒外方块位置变化或关联不唯一，请重新识别")
            remaining.remove(hits[0])
    if any(abs(a - b) > 2 for a, b in zip(reference["start"], now["start"], strict=True)):
        raise ValueError("预检后从臂起点变化，请重新识别")
    if math.dist(reference["target_mm"], now["target_mm"]) > 2:
        raise ValueError("方块位置变化，请重新识别")
    if now["options"]["until"] == "place" and (
        not reference["release_xy_mm"] or math.dist(reference["release_xy_mm"], now["release_xy_mm"]) > 2
    ):
        raise ValueError("盒子或投放点变化，请重新识别")


def lock_preview(scene, reference, slots):
    """Only the already displayed B can enter the second preflight. Recompute its clearance."""
    import numpy as np

    if not reference or not reference.get("act_slots") or reference["options"].get("blocks") != slots:
        raise ValueError("缺少对应数量的空位预检，请重新识别")
    colour = reference.get("rim_colour")
    rim = np.asarray(reference.get("rim_mm"), dtype=float)
    point = np.asarray(reference.get("release_xy_mm"), dtype=float)
    if (
        scene.rim is None or colour not in ("blue", "white") or rim.shape != (4, 2)
        or point.shape != (2,) or not np.isfinite(rim).all() or not np.isfinite(point).all()
    ):
        raise ValueError("预检盒沿或落点缺失，请重新识别")
    scene.rim.check(replace(scene.rim, xy=rim, blue=colour == "blue"))
    if not scene.safe_slot(point):
        raise ValueError("预检落点净空不足，请重新识别")
    return replace(scene, preferred_slot=tuple(point.tolist()))


def result_detail(result: dict, action: str) -> str:
    if not result.get("stop", {}).get("torque_release_verified"):
        raise RuntimeError("未收到卸力回执，请现场核对设备")
    if not result.get("session_completed") or result.get("task_error"):
        raise RuntimeError("流程未完成，请核对日志")
    if action == "hover":
        return "已完成 S 悬停，已确认卸力"
    placed = result.get("counts", {}).get("placed")
    if action == "place":
        if placed != 1:
            raise RuntimeError("没有单块入盒成功记录")
        return "已验收入盒，已确认卸力"
    requested = SLOT_PLACES[action]
    unknown = result.get("unverified")
    config = result.get("config", {})
    if (
        not config.get("act_slots")
        or config.get("blocks") != requested
        or type(placed) is not int
        or type(unknown) is not int
        or min(placed, unknown) < 0
        or placed + unknown != requested
        or result.get("reviewed_releases") != requested
    ):
        raise RuntimeError("空位取放计数不完整，请核对日志")
    if unknown:
        return f"计划 {requested} 块，确认入盒 {placed} 块，待核对 {unknown} 块。已确认卸力"
    return f"已确认全部 {requested} 块入盒，已确认卸力"


def mark(panel, folder):
    import cv2

    path = folder / "selection.png"
    if path.exists():
        ok, buf = cv2.imencode(".jpg", cv2.imread(str(path)))
        if ok:
            write(panel.root / "selection.jpg", buf.tobytes())


def prepare(
    follower, arm, cameras, calibration, panel, mode, pool, engine, *, preview=False, slots=0, reference=None
):
    import cv2
    import numpy as np
    from scripts.DualArmLab import devices, executor, hover_trial, teleop_guard
    from scripts.DualArmLab.calibration import core
    from scripts.DualArmLab.interface import action_request
    from scripts.DualArmLab.pick import aligned, cli, live
    from scripts.DualArmLab.wrist_turns import WristTurns

    profile, ref, policy, spec, height = calibration
    bus = follower.bus
    folder = panel.folder
    if any(teleop_guard.torque_state(bus).values()):
        raise ValueError("从臂尚未卸力，不能预检")
    turns = WristTurns()
    fk = hover_trial.ServoFK(bus)
    rows, _ = hover_trial.sample_pose(
        bus, fk, arm.robot.id, core.digest(devices.calibration_path(arm)), turns=turns
    )
    for row in rows:
        row["purpose"] = "pick_park"
    hover_trial.save_rows(folder / "samples.jsonl", rows)
    if turns.offsets or any(teleop_guard.torque_state(bus).values()):
        raise ValueError("请先核对腕部跨圈及卸力状态，本页不清圈")
    trial = hover_trial.fit_trial(ref, rows, profile, rows[-1], fk, trial_speed=1.0)
    robot = trial.setup.arm
    camera = trial.setup.camera
    q = np.array(rows[-1]["state"])
    raw = rows[-1]["follower_raw"]
    planner = cli.Planner(robot, trial.ready, 20.0)
    driver = aligned.AlignedDriver(engine, pool, spec)
    driver.bind(robot, rows[-1], camera.intrinsics.calibration_id, planner.opening)
    if not preview and mode == "place" and engine is None:
        raise ValueError("ACT 尚未就绪")
    if mode == "hover":
        driver = cli.Scripted()
    low = float(robot.forward(q, require_down=False)[:, 2].min())
    contact_z = low if abs(low - hover_trial.TABLE_Z) <= 5 else None
    options = cli.Options(
        until=mode, blocks=slots or 1, retries=0, seconds=25, refine_s=True, act_slots=bool(slots)
    )
    frames = live.fresh_frames(cameras)
    for index, image in enumerate(frames):
        if not cv2.imwrite(str(folder / f"scan_{index}.png"), image):
            raise OSError("无法保存本轮原图")
    panel.check()
    try:
        scene = cli._selection(camera, frames, height, options, folder)
        if not slots and (len(scene.outside) != 1 or scene.inside or scene.unresolved):
            raise ValueError("请在盒外只放一个黑块，并清空投放盒")
        if slots and not preview:
            scene = lock_preview(scene, reference, slots)
        route = cli._preview(planner, camera, q, scene, frames[-1], options, folder, contact_z)
    finally:
        mark(panel, folder)
    tracking = executor.HoldTracking.for_trial(bus, robot.speed_deg_s, pick=True)
    executor._check_sequence(bus, [action_request(x.tolist()) for p in route.paths for x in p.q],
                             raw, tracking=tracking)
    if preview:
        return read(folder / "preview.json")
    return dict(follower=follower, cameras=cameras, trial=trial, planner=planner, scene=scene, route=route,
                driver=driver, options=options, raw=raw, rim_height=height, folder=folder,
                policy_path=policy if mode == "place" else None, turns=turns, panel=panel)


def run(panel):
    from scripts.DualArmLab import devices, record_video
    from scripts.DualArmLab.calibration import core
    from scripts.DualArmLab.pick import aligned, live

    panel.check()
    config = read(CONFIG)
    calibration = station(config)
    cfg, arm, specs = hardware(config, calibration[0])
    engine = reference = None
    modes = []
    with contextlib.ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="act"))
        cameras = stack.enter_context(record_video.open_cameras(specs))
        finished = threading.Event()
        thread = threading.Thread(target=images, args=(panel, cameras, finished), daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(finished.set)
        print("预览已打开，请在孪生页面操作。关闭页面会停止当前请求。", flush=True)
        time.sleep(3.5)
        action = "scan"
        if (panel.root / "manual_scan").exists():
            panel.check()
            panel.notify("preview", "请核对双摄和取放数量，点「重新识别」检查目标与盒内空位。")
            action = panel.command()
        while True:
            panel.check()
            panel.folder = LOGS / core.stamp()
            panel.folder.mkdir(parents=True, mode=0o700)
            (panel.root / "selection.jpg").unlink(missing_ok=True)
            panel.notify("scanning", "正在重新检查从臂、方块和路径")
            try:
                scanning = action == "scan" or action in SLOT_SCANS
                slots = SLOT_SCANS.get(action, SLOT_PLACES.get(action, 0))
                if not scanning and action not in modes:
                    raise ValueError("本轮没有通过相应的预检")
                if not scanning and action != "hover" and engine is None:
                    panel.notify("scanning", "正在加载原版 0704 并检验推理时延")
                    engine = aligned.load_aligned(calibration[2], "cuda", pool).engine
                panel.check()
                with devices.open_follower(cfg) as follower:
                    if scanning:
                        modes = []
                        reference = None
                        try:
                            reference = prepare(follower, arm, cameras, calibration, panel,
                                                "place", pool, engine, preview=True, slots=slots)
                            if slots:
                                modes = [f"place_slots_{slots}"]
                                detail = (f"计划空位取放 {slots} 块。请核对首块、落点 B 和现场净空。"
                                          "后续逐块重新选点，每次到 S 均需现场确认。")
                            else:
                                modes = ["hover", "place"]
                                detail = "已识别单块和空盒。请核对绿圈、投放点 B 和现场净空。"
                        except ValueError as exc:
                            if slots:
                                raise
                            # 悬停另作独立预检，绝不以悬停结果授权入盒。
                            panel.check()
                            failed = panel.folder
                            panel.record(f"取放预检未通过，{exc}")
                            panel.folder = LOGS / core.stamp()
                            panel.folder.mkdir(mode=0o700)
                            try:
                                reference = prepare(follower, arm, cameras, calibration, panel,
                                                    "hover", pool, engine, preview=True)
                            except ValueError as hover_error:
                                mark(panel, failed)
                                raise ValueError(f"取放预检失败，{exc}。悬停预检失败，{hover_error}") from exc
                            modes = ["hover"]
                            detail = f"仅悬停预检通过。完整取放不可用，{exc}"
                        panel.check()
                        panel.record(detail)
                        panel.notify("ready", detail, modes=modes)
                    else:
                        mode = "place" if slots else action
                        kwargs = prepare(follower, arm, cameras, calibration, panel, mode, pool, engine,
                                         slots=slots, reference=reference)
                        compare(reference, read(panel.folder / "preview.json"))
                        panel.check()
                        panel.slots = slots
                        if slots:
                            print(f"本轮空位取放 {slots} 块。每次到 S 均需确认。"
                                  "计不清新增块时记待核对，仍可能继续下一块。", flush=True)
                        print("请核对网页标记图、空爪、盒沿高度、线缆、人员净空及断电条件。"
                              "主摄复位后未重新实测，不能仅凭预览认定已对中。", flush=True)
                        modes = []
                        live.execute(**kwargs)
                        result = read(panel.folder / "result.json")
                        if not result and not (panel.folder / "recheck.json").exists():
                            detail = "已取消，未上力。请重新识别。"
                        else:
                            detail = result_detail(result, action)
                        panel.record(detail)
                        if not result:
                            panel.notify("preview", detail)
                        else:
                            return detail
            except (ValueError, OSError, RuntimeError) as exc:
                if panel.power_possible or (panel.folder / "result.json").exists():
                    raise
                modes = []
                panel.check()
                panel.record(str(exc))
                panel.notify("error", f"{exc}。可原地重新识别。")
            action = panel.command()


def main(root):
    if not sys.stdin.isatty() or not root.is_dir() or root.stat().st_uid != os.getuid():
        raise RuntimeError("需要本人现场终端和本次会话目录")
    panel = Panel(root)
    try:
        with (CONFIG.parent / "auto.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            panel.notify("starting", "正在检查工位并打开双摄")
            detail = run(panel)
    except Exception as exc:
        traceback.print_exc()
        detail = str(exc) or type(exc).__name__
        if panel.folder:
            result = read(panel.folder / "result.json")
            if result.get("stop", {}).get("torque_release_verified"):
                detail += "，已确认卸力"
            elif panel.power_possible:
                detail += "，请现场核对卸力状态"
            with contextlib.suppress(OSError):
                panel.record(detail)
    print(detail, flush=True)
    panel.notify("idle", detail, done=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
