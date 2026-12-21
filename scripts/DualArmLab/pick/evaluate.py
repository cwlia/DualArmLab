"""用真实 S–H 片段逐帧对照本地 ACT。只读文件，不启动设备，不执行预测动作。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from .. import rollout
from ..interface import AXES, FPS, IMAGE_KEYS, IMAGE_SHAPE, PICK_TASK, action_request, dataset_info

if TYPE_CHECKING:
    from pathlib import Path

    from lerobot.inference.sync import SyncInferenceEngine


def compare_all(engine: SyncInferenceEngine, root: Path, limit: int | None) -> dict:
    """每集独立重置策略。数据集指标按帧汇总，避免平均各集的分位数。"""
    count = dataset_info(root)["total_episodes"]
    episodes = []
    for index in range(count):
        episode = compare(engine, root, index, limit)
        episodes.append(episode)
        print(
            f"完成 {index + 1}/{count} 集，本集 {episode['frames']} 帧，越界 {episode['invalid']} 帧。",
            flush=True,
        )
    latencies = [row["latency_ms"] for e in episodes for row in e["rows"]]
    return {
        "frames": len(latencies),
        "axes": list(AXES),
        "allowed_for_motion": False,
        "episodes": episodes,
        "mae": np.average(
            [e["mae"] for e in episodes], axis=0, weights=[e["frames"] for e in episodes]
        ).tolist(),
        "p95_ms": float(np.percentile(latencies, 95)),
        "invalid": sum(e["invalid"] for e in episodes),
    }


def compare(engine: SyncInferenceEngine, root: Path, episode: int, limit: int | None) -> dict:
    """固定使用记录的状态。逐帧误差不计作闭环抓取成功率。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info = dataset_info(root)
    if not 0 <= episode < info["total_episodes"] or (limit is not None and limit <= 0):
        raise ValueError("集号越界或 --limit 不是正数")
    dataset = LeRobotDataset(
        repo_id=f"local/{root.name}", root=root, episodes=[episode], video_backend="pyav"
    )
    meta = dataset.meta.episodes[episode]
    if list(meta["tasks"]) != [PICK_TASK]:
        raise ValueError("需要抓取专项 dataset_pick，请检查任务与 S、H 裁剪")
    n = int(meta["length"])
    if len(dataset) != n or n == 0:
        raise ValueError("实际帧数与集的元信息不匹配")
    engine.reset()
    rows = []
    for i in range(min(n, limit or n)):
        item = dataset[i]
        if (
            int(item["episode_index"]) != episode
            or int(item["frame_index"]) != i
            or abs(float(item["timestamp"]) - i / FPS) > 0.0001
        ):
            raise ValueError("集号、帧号或时间戳不连续")
        state = item["observation.state"].cpu().numpy()
        expected = item["action"].tolist()
        action_request(expected)
        action_request(state.tolist())
        frame = {"observation.state": state.astype(np.float32)}
        for key in IMAGE_KEYS:
            image = item[key].cpu().numpy().transpose(1, 2, 0)
            if (
                image.shape != IMAGE_SHAPE
                or not np.isfinite(image).all()
                or image.min() < 0
                or image.max() > 1
            ):
                raise ValueError(f"{key} 应为双摄原始 RGB 解码结果")
            frame[key] = np.ascontiguousarray(np.rint(image * 255).astype(np.uint8))
        start = time.perf_counter_ns()
        prediction = rollout.predict(engine, frame)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        # 保留越界的预测用于离线排错。本函数没有动作下发入口。
        try:
            action_request(prediction)
            problem = None
        except ValueError as exc:
            problem = str(exc)
        rows.append(
            {
                "frame": i,
                "state": state.tolist(),
                "reference": expected,
                "prediction": prediction,
                "latency_ms": elapsed,
                "invalid": problem,
            }
        )
    engine.reset()
    delta = np.array([r["prediction"] for r in rows]) - np.array([r["reference"] for r in rows])
    return {
        "episode": episode,
        "frames": len(rows),
        "axes": list(AXES),
        "allowed_for_motion": False,
        "mae": np.mean(np.abs(delta), axis=0).tolist(),
        "p95_ms": float(np.percentile([r["latency_ms"] for r in rows], 95)),
        "invalid": sum(r["invalid"] is not None for r in rows),
        "rows": rows,
    }
