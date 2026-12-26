"""Local S–H incremental ACT adapter. No device access or simulation imports."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np

from ..calibration.core import digest
from ..interface import (
    FPS,
    IMAGE_KEYS,
    IMAGE_SHAPE,
    MODEL_INTERFACE,
    PICK_TASK,
    action_request,
    model_interface,
    read_json,
)
from ..teleop_guard import MAX_SAMPLE_AGE_S
from .orientation import GraspWindow
from .policy import ACT

if TYPE_CHECKING:
    from concurrent.futures import Future, ThreadPoolExecutor
    from pathlib import Path

    from ..hover_trial import ServoArm
    from .plan import Route
    from .policy import Feedback, View


def check_package(path: Path) -> dict:
    spec = read_json(path / "aligned.json")
    if spec.get("format") != "aligned-act-0704-r5-v1" or FPS != 30:
        raise ValueError("不支持的增量 ACT 格式或帧率")
    contract = read_json(path / MODEL_INTERFACE)
    if contract != {**model_interface(), "training_tasks": [PICK_TASK]}:
        raise ValueError("增量 ACT 的 S 至 H 输出接口不匹配")
    for name in ("act.safetensors", "vision.safetensors", "rgb.safetensors", "config.json"):
        if digest(path / name) != spec.get("files", {}).get(name):
            raise ValueError(f"增量 ACT 文件校验不通过 {name}")
    cfg = read_json(path / "config.json")
    if cfg.get("type") != "act" or cfg.get("chunk_size") != 30 or cfg.get("n_action_steps") != 1:
        raise ValueError("需要 30 步预测、单步执行的 ACT")
    if not math.isfinite(spec["observation_table_mm"]):
        raise ValueError("模型观测基准无效")
    return spec


class Network:
    """0704 frozen vision and incremental head. Only immutable inputs cross the worker boundary."""

    def __init__(self, path: Path, device: str) -> None:
        import torch
        from safetensors.torch import load_file

        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACT as Transformer

        class Features(torch.nn.Module):
            def forward(self, x):
                return {"feature_map": x}

        cfg = ACTConfig.from_pretrained(path, local_files_only=True)
        cfg.pretrained_backbone_weights = None
        cfg.dim_model, cfg.dim_feedforward = 128, 512
        cfg.n_encoder_layers, cfg.n_decoder_layers, cfg.n_heads = 3, 2, 4
        cfg.dropout, cfg.use_vae, cfg.pretrained_path = 0.08, False, None
        self.device = device
        self.net = Transformer(cfg)
        self.vision = self.net.backbone
        self.vision.load_state_dict(load_file(str(path / "vision.safetensors")), strict=True)
        self.net.backbone = Features()
        weights = load_file(str(path / "act.safetensors"))
        self.offset, self.scale, self.limits = (weights.pop(k).to(device) for k in ("offset", "scale", "limits"))
        self.net.load_state_dict({k.removeprefix("core."): v for k, v in weights.items()}, strict=True)
        self.net.to(device).eval()
        self.vision.to(device).eval()
        rgb = load_file(str(path / "rgb.safetensors"), device=device)
        self.mean, self.std = (
            torch.stack([rgb[f"{k}.{field}"].reshape(3, 1, 1) for k in IMAGE_KEYS])
            for field in ("mean", "std")
        )

    def reset(self) -> None:
        # No action queue or recurrent state. The driver owns the per-grasp reference.
        pass

    def predict(self, pose: np.ndarray, top: np.ndarray, wrist: np.ndarray) -> list[float]:
        import torch

        from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

        with torch.no_grad():
            x = torch.as_tensor(np.stack([top, wrist]), device=self.device).float().permute(0, 3, 1, 2) / 255
            x = (x - self.mean) / (self.std + 1e-8)
            images = [
                torch.nn.functional.avg_pool2d(self.vision(x[i:i + 1])["feature_map"], (3, 4))
                for i in range(2)
            ]
            state = torch.as_tensor(pose[None], dtype=torch.float32, device=self.device)
            inputs = {OBS_STATE: (state - self.offset) / self.scale * 3, OBS_IMAGES: images}
            z = self.net(inputs)[0][0].float()
            if tuple(z.shape) != (30, 6) or not torch.isfinite(z).all():
                raise ValueError("增量 ACT 预测无效")
            motion = z[0, :5].tanh() * self.limits
            xyz = motion[:3]
            xyz = xyz / (xyz.norm() / (50 / 30)).clamp_min(1.0)
            opening = (100 * torch.sigmoid(z[14:19, 5] - 2.2)).mean()
            return torch.cat((xyz, motion[3:], opening.reshape(1))).cpu().tolist()


class AlignedDriver(ACT):
    """The native ACT loop owns freshness, cancellation, handoff and one in-flight prediction."""

    def __init__(self, network: Network, worker: ThreadPoolExecutor, spec: dict) -> None:
        super().__init__(network, worker)
        self.spec = spec
        self.window: GraspWindow | None = None
        self.arm: ServoArm | None = None
        self.origin: np.ndarray | None = None
        self.table = float(spec["observation_table_mm"])

    def bind(self, arm: ServoArm, sample: dict, camera_id: str, opening: float) -> None:
        if self.active or self.arm is not None:
            raise RuntimeError("不能重新绑定增量 ACT")
        if (
            sample["servo_calibration_sha256"] != self.spec["servo_sha256"]
            or sample["model_sha256"] != self.spec["model_sha256"]
            or arm.fk.model_sha256 != self.spec["model_sha256"]
            or camera_id != self.spec["camera_id"]
            or not math.isclose(arm.offset, self.spec["j3_deg"], abs_tol=1e-6)
            or (arm.speed_deg_s, arm.speed_mm_s, opening) != (20.0, 50.0, 20.0)
        ):
            raise ValueError("增量 ACT 需要匹配的工位、几何标定、1 倍速和 20% 张爪")
        if "controller_table_mm" in self.spec:
            from ..hover_trial import TABLE_Z

            correction = float(self.spec["frame_shift_mm"])
            if not (
                self.spec["controller_table_mm"] == TABLE_Z
                and 0 <= correction <= 10
                and math.isclose(TABLE_Z - correction, self.table, abs_tol=1e-6)
            ):
                raise ValueError("测量高度、控制器基准与训练特征不匹配")
            self.table = TABLE_Z - correction
            self.guard_table = TABLE_Z
        self.arm = arm

    def start(self, route: Route) -> None:
        if self.arm is None or not math.isclose(route.j3_offset_deg, self.arm.offset, abs_tol=1e-6):
            raise ValueError("增量 ACT 未绑定本轮机械臂或 J3 补偿不一致")
        super().start(route)
        self.origin = None

    def step(self, obs: Feedback, view: View, *, previous: np.ndarray | None = None) -> np.ndarray | None:
        if not self.active or self.arm is None:
            raise RuntimeError("增量 ACT 未接管")
        if previous is None or previous.shape != (6,) or obs.state.shape != (6,):
            raise ValueError("增量 ACT 需要上一条已接受的六轴命令及真实反馈")
        action_request(previous.tolist())
        action_request(obs.state.tolist())
        if self.origin is None:
            self.origin = self.arm.forward(previous).mean(0)
            self.shift = max(0.0, float(self.origin[1]) + 20.0)
        return super().step(obs, view, previous=previous)

    def _submit(self, frame: dict[str, np.ndarray]) -> Future[list[float]]:
        # FK remains on the controller thread. No shared arm or bus enters the inference worker.
        q = np.array(self.in_flight["state"], dtype=float)
        neutral = q.copy()
        neutral[5] = 20.0
        centre = self.arm.forward(neutral).mean(0)
        state = np.r_[centre[0], centre[1] - self.shift, centre[2] - self.table, sum(q[1:4]), q[4:]]
        return self.worker.submit(self.engine.predict, state, frame[IMAGE_KEYS[0]], frame[IMAGE_KEYS[1]])

    def _decode(self, values: list[float], obs: Feedback, previous: np.ndarray | None) -> list[float]:
        if previous is None or self.arm is None or self.origin is None:
            raise RuntimeError("增量 ACT 缺少本次接管基准")
        v = np.array(values, dtype=float)
        if v.shape != (6,) or not np.isfinite(v).all() or not 0 <= v[5] <= 100:
            raise ValueError("增量 ACT 输出无效")
        if np.linalg.norm(v[:3]) > 50 / FPS + 1e-5 or abs(v[3]) > 1.80001 or abs(v[4]) > 20 / FPS + 1e-5:
            raise ValueError("增量 ACT 超出模型单步范围")
        arm = self.arm
        q = obs.state
        seed = previous.copy()
        seed[5] = 20.0
        centre = arm.forward(seed).mean(0)
        # The learned feature reference never changes the controller's absolute table or clearance.
        height = arm.forward(q).mean(0)[2] - self.table
        space = arm.limits[3, 1] - max(q[3], previous[3])
        if obs.contact and 0 < space < 3.5 and v[2] > 0 and 76 <= height <= 125:
            v[:5] *= np.clip((space - 1.25) / 2.25, 0, 1)
        if not obs.contact and self.shift > 0:
            if height > 30:
                v[5] = max(20.0, v[5])
            xy = centre[:2] - self.origin[:2]
            for j, bound in enumerate((8.0, 5.0)):
                if v[j] < 0:
                    v[j] = max(v[j], min(0.0, -bound - xy[j]))
        if self.shift > 0 and v[2] < 0:
            v[2] *= np.clip(height - 9.5, 0, 1)
        # Keep training features in the measured frame. Slow descent in the stricter
        # controller frame, reserving one mm above the existing 3 mm hard stop.
        if "controller_table_mm" in self.spec and v[2] < 0:
            geometry = previous.copy()
            if obs.contact:
                geometry[5] = q[5]
            low = min(arm.forward(q)[:, 2].min(), arm.forward(geometry)[:, 2].min())
            v[2] = max(v[2], -max(0.0, low - self.guard_table - 4.0))
        if self.window is not None:
            self.window.constrain(arm, obs, previous, centre, v)
        seed[4] += v[4]
        raw = arm.solve(seed, centre + v[:3], sum(previous[1:4]) + v[3])
        delta = raw[:5] - previous[:5]
        raw[:5] = previous[:5] + delta / max(1.0, np.max(np.abs(delta)) / (arm.speed_deg_s / FPS))
        raw[5] = v[5]
        if time.perf_counter_ns() - self.submitted_ns > MAX_SAMPLE_AGE_S * 1e9:
            raise RuntimeError("增量 ACT 解码完成时结果已过期")
        self.in_flight.update(previous_command=previous.tolist(), incremental=values, adjusted=v.tolist())
        return raw.tolist()


def load_aligned(path: Path, device: str, worker: ThreadPoolExecutor) -> AlignedDriver:
    spec = check_package(path)
    network = Network(path, device)
    image = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    state = np.array([233, -39, 85, 85, -95, 20])
    worker.submit(network.predict, state, image, image).result()
    for _ in range(3):
        start = time.perf_counter()
        worker.submit(network.predict, state, image, image).result()
        if time.perf_counter() - start >= MAX_SAMPLE_AGE_S:
            raise RuntimeError("增量 ACT 预热超过控制器时限，请核对推理设备")
    print("增量 ACT 0704 推理预热完成，等待工位匹配。")
    return AlignedDriver(network, worker, spec)
