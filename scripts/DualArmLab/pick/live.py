"""实机仅使用一个串口所有者。实测、下发、回读同线程执行，推理不访问设备。"""

from __future__ import annotations

import json
import os
import select
import sys
import termios
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from .. import executor, teleop_guard as guard
from ..hover_trial import TABLE_Z
from ..hover_vision import FRAMES
from ..interface import FPS, PICK_SPEEDS, action_request
from ..joints import JOINTS
from ..motion_log import MotionLog
from . import validation
from .policy import MAX_SKEW_NS, Feedback, View
from .report import record_result
from .scene import Scene, observe
from .task import Task

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.robots.so_follower import SO101Follower

    from ..hover_trial import Trial
    from ..vision_calibration import TopCalibration
    from ..wrist_turns import WristTurns
    from .plan import Planner, Route, Until
    from .policy import Driver
    from .task import Options


class Panel(Protocol):
    """只传递界面心跳、停止请求和进度，不能代替现场口令。"""

    def check(self) -> None: ...
    def notify(self, state: str, detail: str, phase: str) -> None: ...


def _check(panel: Panel | None) -> None:
    if panel is not None:
        try:
            panel.check()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"面板状态异常，停止继续动作。{exc}") from exc


def _notify(panel: Panel | None, state: str, detail: str, phase: str) -> None:
    if panel is not None:
        try:
            panel.notify(state, detail, phase)
        except Exception:
            # 进度通知不能打断现场的保持与卸力流程。心跳和停止由 check 检查。
            pass


def _terminal_line() -> str:
    # 直接读取规范模式终端的一行，避免文本缓冲区预取后续口令，绕过下次 tcflush。
    line = os.read(sys.stdin.fileno(), 4096)
    if not line:
        raise EOFError("现场终端断开")
    return line.decode(errors="replace") if line.endswith(b"\n") else "\n"


def _confirm_start(word: str, panel: Panel | None, seconds: int = 45) -> bool:
    prompt = f"{seconds} 秒内输入 {word} 并回车，其余取消 > "
    if panel is None:
        start = time.monotonic()
        return input(prompt).strip() == word and time.monotonic() - start <= seconds
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(prompt, end="", flush=True)
    _notify(panel, "confirm", f"核对标记图、空爪和路径清空后，在现场终端输入 {word}。", word)
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        _check(panel)
        if select.select([sys.stdin], [], [], min(0.05, remaining))[0]:
            entered = _terminal_line()
            _check(panel)
            return entered.strip() == word and time.monotonic() <= deadline
    return False


def snapshot(cameras: dict[str, OpenCVCamera]) -> View:
    images, stamps = [], []
    for name in ("top", "wrist"):
        cam = cameras[name]
        with cam.frame_lock:
            stamp, image = cam.latest_timestamp, cam.latest_frame
            if stamp is None or image is None:
                raise ValueError(f"{name} 缺帧")
            stamps.append(round(stamp * 1e9))
            images.append(image.copy())
    return View(*images, *stamps)


def fresh_frames(cameras: dict[str, OpenCVCamera], *, timeout: float = 2.0) -> list[np.ndarray]:
    """静止选块和复拍时跳过迟到帧，整批共用期限。运动循环不在这里等图。"""
    start = time.perf_counter_ns()
    last = start
    images = []
    while len(images) < FRAMES:
        view = snapshot(cameras)
        now = time.perf_counter_ns()
        if now - start > timeout * 1e9:
            raise ValueError(
                f"双摄采图超时，{timeout:g} 秒内取得 {len(images)}/{FRAMES} 帧。"
                f"最新主摄画面距现在 {(now - view.top_ns) / 1e6:.1f} ms，"
                f"腕摄 {(now - view.wrist_ns) / 1e6:.1f} ms，要求均不超过 {MAX_SKEW_NS / 1e6:g} ms"
            )
        if view.top_ns > last and view.wrist_ns >= start and view.ready_for_scan(now):
            images.append(cv2.cvtColor(view.top, cv2.COLOR_RGB2BGR))
            last = view.top_ns
        else:
            time.sleep(0.004)
    return images


def check_camera(
    cameras: dict[str, OpenCVCamera],
    camera: TopCalibration,
    rim_height: float,
    until: Until,
    *,
    rim_samples: list[list[list[float]] | None] | None = None,
    act_slots: bool = False,
) -> Scene:
    return observe(
        camera, fresh_frames(cameras), rim_height, until=until, rim_samples=rim_samples, act_slots=act_slots
    )


class JointResponse:
    """反馈与上次已回读的目标配对。起抬短暂滞后时维持原目标，禁止继续累加动作。"""

    WINDOW_S = 0.5
    J2_WAIT_S = 0.15
    MIN_RESPONSE_DEG = 0.25

    def __init__(self) -> None:
        self.history: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=guard.MAX_FPS // 2 + 2)
        self.wait: tuple[float, float, float] | None = None

    def reset(self) -> None:
        self.history.clear()
        self.wait = None

    def ready(self, now: float, actual: np.ndarray, verified: np.ndarray, *, fast_lift: bool) -> bool:
        """返回 False 时只读反馈，不消耗轨迹帧。等待有独立期限，不能随滑窗滚动重置。"""
        self.history.append((now, actual[:5].copy(), verified[:5].copy()))
        while len(self.history) > 1 and now - self.history[1][0] >= self.WINDOW_S:
            self.history.popleft()
        start, _, goal = self.history[0]
        if now - start >= self.WINDOW_S:
            delta = verified[:5] - goal
            positions = np.stack([s for _, s, _ in self.history])
            span = np.ptp(positions, axis=0)
            for i in np.flatnonzero((abs(delta) > 6) & (span < self.MIN_RESPONSE_DEG)):
                if i != 1 or not fast_lift:
                    raise ValueError(
                        f"J{i + 1} 半秒无响应，已下发目标变化 {abs(delta[i]):.2f}°，实测变化 {span[i]:.3f}°"
                    )
                if self.wait is None:
                    direction = float(np.sign(delta[i]))
                    origin = float(np.min(direction * positions[:, i]))
                    self.wait = (now, direction, origin)
        if self.wait is None:
            return True
        since, direction, origin = self.wait
        progress = direction * actual[1] - origin
        if progress >= self.MIN_RESPONSE_DEG:
            self.wait = None
            return True
        if now - since >= self.J2_WAIT_S:
            raise ValueError(
                f"J2 起抬响应不足，保持原目标额外观察 {self.J2_WAIT_S * 1000:g} ms 后"
                f"向目标移动 {progress:.3f}°，要求至少 {self.MIN_RESPONSE_DEG:g}°。请检查负载和机械干涉"
            )
        return False


class Live:
    def __init__(
        self,
        arm: executor.Executor,
        planner: Planner,
        camera: TopCalibration,
        cameras: dict[str, OpenCVCamera],
        state: np.ndarray,
        worker: ThreadPoolExecutor,
        rim_height: float,
        folder: Path,
        *,
        scripted: bool = False,
        validating: bool = False,
        act_slots: bool = False,
        panel: Panel | None = None,
        confirm_pick: bool = False,
    ) -> None:
        self.panel = panel
        self.confirm_pick = confirm_pick
        self.validating = validating
        self.act_slots = act_slots
        self.arm = arm
        self.planner = planner
        self.camera = camera
        self.cameras = cameras
        self.feedback = Feedback(state, time.perf_counter_ns(), False)
        self.worker = worker
        self.rim_height = rim_height
        self.folder = folder
        self.previous = time.monotonic()
        self.response = JointResponse()
        self.fast_scripted = scripted and planner.arm.speed_deg_s == PICK_SPEEDS[2.0][0]
        self.image_index = 0
        self.last_stamps: tuple[int, int] | None = None
        self.refine_view: View | None = None
        self.first_height = planner.arm.forward(state, require_down=False)[:, 2].min()
        self.lifted = self.first_height > TABLE_Z + 6

    def view(self) -> View:
        view = snapshot(self.cameras)
        view.check(time.perf_counter_ns(), self.feedback.state_ns)
        self.last_stamps = view.top_ns, view.wrist_ns
        return view

    def event(self, name: str, **values: object) -> None:
        self.arm.log.event(name, **values)
        if name == "prediction":
            return
        if name == "phase":
            phase = str(values["phase"])
            _notify(self.panel, "running", f"正在执行 {phase}", phase)
            print("  →", values["phase"], flush=True)
        elif name == "placement_unverified":
            print("框内新增数量待核对，本次不计成功，记录实际松爪位置。", flush=True)
        elif name == "j6_contact":
            print(
                f"J6 已切到夹持保持，实测开度 {values['opening']:.2f}%，"
                f"保持目标 {values['command']:.2f}%，电流原值 {values['current_raw']}，"
                f"负载原值 {values['load_raw']}。抬升后验抓。",
                flush=True,
            )
        else:
            print(name, values, flush=True)
        if self.panel is not None:
            message = {
                "S_refine": "正在纠偏至 S 点",
                "takeover": "ACT 已接管抓取",
                "handoff": "正在验抓",
                "verified": "验抓通过，复核盒沿",
                "release_authorized": "释放区检查通过",
                "placed": "方块入盒复核通过",
                "placement_unverified": "入盒待核对，本次不计成功",
            }.get(name)
            if message:
                _notify(self.panel, "running", message, name)
        if name in ("S", "handoff", "release_authorized", "placed", "placement_unverified"):
            self.image_index += 1
            view = self.view()
            prefix = f"{self.image_index:02d}-{name}"

            def save() -> None:
                for key, image in (("top", view.top), ("wrist", view.wrist)):
                    if not cv2.imwrite(
                        str(self.folder / f"{prefix}-{key}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    ):
                        raise OSError("保存调试图失败")

            self.compute(save)
            if name == "S":
                self.refine_view = None
                if self.confirm_pick:
                    if not self._ask(
                        "S 已收敛。请在运动范围外目视核对夹爪确实在方块正上方、下方净空。"
                        "确认输入 PICK 并回车后由 ACT 下探夹取、验抓并入盒。不确定请回车停止。",
                        "PICK",
                    ):
                        raise ValueError("未确认 S 对中，取消 ACT")
                    # 等待口令时仍在采集反馈。重新检查双摄同步，再由 Task 复核 S 几何。
                    self.view()
                    _check(self.panel)

    def _monitor(self, phase: str, actual: np.ndarray, now: float) -> bool:
        turning = phase in ("ready", "open", "S", "home", "observe")
        tips = self.planner.arm.forward(actual, require_down=not turning)
        low = tips[:, 2].min()
        if low > TABLE_Z + 6:
            self.lifted = True
        if (not self.lifted and low < self.first_height - 0.5) or (self.lifted and low < TABLE_Z + 2):
            raise ValueError("实测指尖距桌面不足，暂停")
        if phase in ("B", "lower", "R", "E") and low < TABLE_Z + self.rim_height + 4:
            raise ValueError("实测指尖距框沿过近，暂停")
        # 本周期先读位置后写目标，待发 q 不可能已产生反馈。
        previous = guard._units(self.arm.bus, self.arm.previous)
        return self.response.ready(
            now,
            actual,
            np.array([previous[n] for n in JOINTS]),
            fast_lift=self.fast_scripted and phase == "pick" and self.arm.controller.state == "夹持保持",
        )

    def tick(self, phase: str, q: np.ndarray | None, raw: np.ndarray | None = None) -> None:
        if q is None:
            # 等待规划或异常保持时不沿用上次的计时，也不让相机故障打断卸力提示。
            self.response.reset()
        elif phase not in ("pick", "B", "lower"):
            # 抓取和持物阶段由 Task 在本次动作前取双摄，其余阶段也不带着断流继续走。
            view = self.view()
            if phase == "S_refine":
                self.refine_view = view
        remaining = guard.MAX_FPS // FPS
        initial_opening = self.feedback.state[5]
        while remaining:
            _check(self.panel)
            observing = self.response.wait is not None
            if observing:
                self.view()
            start = time.monotonic()
            guard._fresh(self.previous)
            self.previous = start
            with self.arm.cycle(start) as trace:
                obs = self.arm.get_observation(start, trace)
                actual = np.array(obs.state)
                trace.update(phase=phase)
                if self.last_stamps is not None:
                    trace.update(top_ns=self.last_stamps[0], wrist_ns=self.last_stamps[1])
                if raw is not None:
                    trace["driver_action"] = raw.tolist()
                waiting = q is not None and not self._monitor(phase, actual, start)
                if (waiting or observing) and (
                    self.arm.controller.state != "夹持保持" or abs(actual[5] - initial_opening) > 2
                ):
                    raise ValueError("J2 起抬复核时夹持状态异常，停止运动")
                if waiting:
                    trace.update(j2_response_wait=True)
                if q is not None and not waiting:
                    if phase in ("B", "lower") and (
                        self.arm.controller.state != "夹持保持" or abs(actual[5] - self.feedback.state[5]) > 2
                    ):
                        raise ValueError("搬运时失去夹持，停止运动")
                    _check(self.panel)
                    self.arm.send_action(action_request(q.tolist()), obs, start, trace)
                else:
                    trace.update(write_attempted=False, command_raw=self.arm.previous)
                self.arm.verify_goals(trace)
                if not waiting:
                    remaining -= 1
                contact = self.arm.controller.state == "夹持保持"
                if contact and not self.feedback.contact:
                    self.event(
                        "j6_contact",
                        opening=float(actual[5]),
                        command=guard._units(self.arm.bus, self.arm.previous)["gripper"],
                        current_raw=obs.currents["gripper"],
                        load_raw=obs.loads["gripper"],
                    )
                self.feedback = Feedback(actual, int(trace["t_state_ns"]), contact)
                # 先回读减压目标，再交给现有的受控停止流程。等待卸力时不发新动作。
                if q is not None and self.arm.controller.state == "闭合受阻":
                    raise ValueError(
                        f"J6 闭合受阻，开度 {actual[5]:.2f}%，电流原值 {obs.currents['gripper']}，"
                        f"负载原值 {obs.loads['gripper']}，无法确认接触，已停止继续夹紧"
                    )
            time.sleep(max(0, 1 / guard.MAX_FPS - (time.monotonic() - start)))

    def compute[T](self, job: Callable[[], T]) -> T:
        """等规划或采图时保持寄存器目标并继续读反馈，不阻塞串口循环。"""
        future = self.worker.submit(job)
        while not future.done():
            self.tick("waiting", None)
        return future.result()

    def scan(self, until: Until) -> Scene:
        if self.validating:
            # 仅撤回空爪后静止采图。等待期间仍按原节拍读状态并保护，运动异常不会被重试。
            return self.compute(
                lambda: validation.capture(
                    lambda: fresh_frames(self.cameras, timeout=validation.SCAN_SECONDS),
                    self.camera,
                    self.rim_height,
                )[0]
            )
        return self.compute(
            lambda: check_camera(self.cameras, self.camera, self.rim_height, until, act_slots=self.act_slots)
        )

    def _ask(self, prompt: str, word: str) -> bool:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        print(prompt, flush=True)
        _notify(self.panel, "running", prompt, word)
        while True:
            self.tick("holding", None)
            if select.select([sys.stdin], [], [], 0)[0]:
                command = _terminal_line() if self.panel is not None else sys.stdin.readline()
                _check(self.panel)
                if not command:
                    raise EOFError("现场终端断开")
                if command.strip() == word:
                    return True
                if word != "RELEASE":
                    return False

    def confirm_grip(self) -> bool:
        return self._ask(
            "J6 与抬升反馈已通过，视觉证据不完整。仅在目视方块确实被夹稳时输入 HELD，按回车停止。", "HELD"
        )

    def save_failed_refine(self) -> None:
        # 只使用最近一次通过同步检查的副本。诊断写盘失败不得打断现场卸力。
        view = self.refine_view
        if view is None:
            return

        def save() -> None:
            try:
                for key, image, stamp in (("top", view.top, view.top_ns), ("wrist", view.wrist, view.wrist_ns)):
                    path = self.folder / f"S_refine_failed-{key}-{stamp}.png"
                    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"写入失败 {path}")
            except (cv2.error, OSError) as exc:
                print(f"纠偏诊断图保存失败，{exc}", flush=True)

        try:
            self.worker.submit(save)
        except RuntimeError as exc:
            print(f"纠偏诊断图未提交，{exc}", flush=True)

    def finish(self) -> None:
        prompt = "已停止发新动作，保持上力。请留在现场，托稳手臂并避开夹口后输入 RELEASE 卸力。"
        _notify(self.panel, "holding", prompt, "RELEASE")
        # 进入终态后禁止面板取消读反馈或代替现场卸力。保留独立的现场终端。
        self.panel = None
        self._ask(prompt, "RELEASE")


def execute(
    follower: SO101Follower,
    cameras: dict[str, OpenCVCamera],
    trial: Trial,
    planner: Planner,
    scene: Scene,
    route: Route,
    driver: Driver,
    options: Options,
    raw: dict[str, int],
    rim_height: float,
    folder: Path,
    policy_path: Path | None = None,
    *,
    turns: WristTurns | None = None,
    panel: Panel | None = None,
) -> None:
    """到此已预览。再次检查关节、相机、目标和执行口令，之后才允许写入。"""
    if panel is not None:
        _check(panel)
        if (
            not options.refine_s or options.until not in ("hover", "place") or options.retries
            or (options.blocks != 1 and not options.act_slots)
        ):
            raise ValueError("自动抓取面板仅允许闭环悬停、单块取放或显式 ACT 空位取放")
        if turns is not None and turns.offsets:
            raise ValueError("从臂存在跨圈，面板不执行清圈")
    options.check_driver(driver, planner)
    if not sys.stdin.isatty() or trial.setup.camera.intrinsics.source != "real":
        raise ValueError("需要现场交互终端及实机主摄标定")
    if options.act_slots != (type(scene) is validation.SlotScene):
        raise ValueError("预检与执行的 ACT 空位模式不一致")
    if options.act_slots and policy_path is None:
        raise ValueError("ACT 空位取放缺少策略路径")
    validating = isinstance(scene, validation.ValidationScene)
    if validating and (
        driver.name != "scripted" or options.until != "place" or policy_path or options.refine_s or panel is not None
    ):
        raise ValueError("验证场景不能用于 ACT 或其它模式")
    bus = follower.bus
    guard._check_calibration(bus, "从臂")
    steps = guard._step_counts(bus, follower.config.max_relative_target)
    tracking = executor.HoldTracking.for_trial(bus, planner.arm.speed_deg_s, pick=True)
    requests = [action_request(q.tolist()) for path in route.paths for q in path.q]
    executor._check_sequence(bus, requests, raw, tracking=tracking)
    print("本次使用本机接触对照，未完成正式精度验收。核对预览和方块位置，空爪、净空、手已移开。")
    if options.act_slots:
        print(f"空位取放 {options.blocks} 块。每次到 S 须确认 PICK，未确认入盒只记待核对。")
        print("相机不能测量堆高。仅在物块低于盒沿且全程看护时确认。")
    elif options.refined_grasp:
        print("单块闭环到 S，收敛后增量 ACT 接管至 H。未收敛即停止，不补抓。")
    if options.until == "place":
        print("本轮一次完成抓取、搬运、下降放块、撤离、回起点和入框复核。请确认盒子和投放点正确。")
        print("视觉验抓通过后自动搬运。若提示 HELD，仅在目视夹稳后输入，随后继续投放。")
    else:
        print("本轮不投放。确认后复拍方块，白框仅用于排除框内块和检查净空。")
    print("六轴将上力。全程看护，可立即断电。Ctrl+C 中断并卸力，手臂和物体可能下落。")
    word = {"hover": "HOVER", "grasp": "GRASP", "place": "PLACE"}[options.until]
    if validating:
        print("标定验证。核实框口和 B 落点，允许局部重叠，未确认入框只记待核对。")
        print("相机不能测堆高。仅在物块未高出框沿且能全程看护时确认，发现突出立即停止。")
    if not _confirm_start(word, panel, 60 if validating else 45):
        print("已取消，未上力。")
        return
    _notify(panel, "running", "已收到启动口令，正在复拍与检查起点，尚未上力。", "recheck")
    # 复拍在电机上力和运动日志之前，单独保留原始角点以排查定位波动。
    samples: list[list[list[float]] | None] = []
    report = {
        "allowed_for_motion": False,
        "until": options.until,
        "preview_rims_mm": [r.xy.tolist() for r in scene.rims],
        "fresh_rims_mm": samples,
        "target_mm": route.target.top_mm.tolist(),
        "passed": False,
    }
    try:
        if validating:
            try:
                fresh, _ = validation.capture(
                    lambda: fresh_frames(cameras, timeout=validation.SCAN_SECONDS),
                    trial.setup.camera,
                    rim_height,
                    samples=samples,
                    guide=scene.rim,
                )
            except validation.RimNotReadyError as exc:
                # 不能拿旧口令一直等到未来某个时刻突然上力。回到只读初检并重新确认。
                raise validation.RimRepreviewError(str(exc)) from exc
        elif options.act_slots:
            fresh = check_camera(
                cameras, trial.setup.camera, rim_height, options.until, rim_samples=samples, act_slots=True
            )
        else:
            fresh = check_camera(cameras, trial.setup.camera, rim_height, options.until, rim_samples=samples)
        if validating and scene.rim is not None and fresh.rim is not None:
            from .scene import _align

            delta = _align(fresh.rim.xy, scene.rim.xy) - scene.rim.xy
            report["inner_rim_delta_mm"] = np.linalg.norm(delta, axis=1).tolist()
            print(f"实测尺寸模型复核。内沿角点最大差 {max(report['inner_rim_delta_mm']):.2f} mm，允许 5 mm。")
        report["fresh_cubes_mm"] = [c.top_mm.tolist() for c in fresh.outside + fresh.inside]
        try:
            scene = planner.recheck(scene, fresh, route, options.until)
        except ValueError as exc:
            if validating:
                raise validation.RepreviewError(str(exc)) from exc
            raise
        report["passed"] = True
    except (ValueError, RuntimeError, OSError) as exc:
        report["error"] = str(exc)
        raise
    finally:
        with (folder / "recheck.json").open("x", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
    _check(panel)
    with (
        record_result(folder),
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="pick-plan") as worker,
        MotionLog("pick", directory=folder).session() as log,
    ):
        log.event(
            "pick_config",
            driver=driver.name,
            policy=str(policy_path.expanduser().resolve()) if policy_path else None,
            speed_deg_s=planner.arm.speed_deg_s,
            speed_mm_s=planner.arm.speed_mm_s,
            **asdict(options),
            opening=planner.opening,
            setup_id=trial.setup.camera.intrinsics.calibration_id,
            j3_offset=planner.arm.offset,
            **({"validation": True} if validating else {}),
        )
        if panel is None and turns is not None:
            turns.recover(bus, raw, log)
        started = time.monotonic()
        current = guard._positions(bus, follower=True, torque=0, startup_log=log)
        if any(abs(raw[n] - current[n]) > 5 for n in JOINTS):
            raise ValueError("预检后从臂被移动，请重新采样")
        guard.convert_action(bus, requests[0], current, startup=True)
        state = guard._units(bus, current)
        _check(panel)
        guard._fresh(started)
        with guard._holding(bus, current, steps, trial=True, log=log) as hold:
            arm = executor.Executor(bus, hold, steps, "pick", log, tracking=tracking)
            station = Live(
                arm,
                planner,
                trial.setup.camera,
                cameras,
                np.array([state[n] for n in JOINTS]),
                worker,
                rim_height,
                folder,
                scripted=driver.name == "scripted",
                validating=validating,
                act_slots=options.act_slots,
                panel=panel,
                confirm_pick=options.act_slots or (panel is not None and options.refined_grasp),
            )
            task = Task(station, planner, driver, options)
            try:
                _check(panel)
                task.run(scene, route)
            except (ValueError, RuntimeError, OSError) as exc:
                log.event("task_error", detail=str(exc))
                print(f"任务中止。{exc}", flush=True)
                if options.refine_s:
                    station.save_failed_refine()
                station.finish()
                raise
            else:
                station.finish()
            finally:
                log.event("counts", **asdict(task.counts))
                print("本轮统计", asdict(task.counts))
        if any(guard.torque_state(bus).values()):
            raise RuntimeError("退出后仍有力矩，请保持距离并立即检查供电")
