# ruff: noqa: N999
"""SO-101 单次执行会话中的目标选择、抓取交接与持物搬运。"""

import argparse
from pathlib import Path


def add_commands(parser: argparse.ArgumentParser) -> None:
    modes = parser.add_subparsers(dest="mode", required=True)
    demo = modes.add_parser("demo", allow_abbrev=False, help="离线合成双摄、URDF 与夹持反馈，不打开设备")
    demo.add_argument(
        "--scenario", choices=("success", "empty-once", "slip", "occluded", "miss"), default="success"
    )
    evaluate = modes.add_parser(
        "evaluate", allow_abbrev=False, help="离线读取 S 至 H 片段，对照本地 ACT 动作与时延"
    )
    evaluate.add_argument("--root", type=Path, required=True, help="dataset_pick 目录")
    episodes = evaluate.add_mutually_exclusive_group()
    episodes.add_argument("--episode", type=int, default=0, help="指定单集，默认第 0 集")
    episodes.add_argument("--all-episodes", action="store_true", help="逐集重置并对照全部抓取片段")
    evaluate.add_argument("--limit", type=int, help="只读每集前 N 帧，默认整集")
    evaluate.add_argument("--output", type=Path, help="新建的离线报告目录")
    scan = modes.add_parser(
        "scan", allow_abbrev=False, help="只开主摄或指定一张历史图片，复算从起点出发的选块方案"
    )
    scan.add_argument("--image", type=Path, help="只使用离线主摄原图，不打开设备")
    preview = modes.add_parser("preview", allow_abbrev=False, help="双摄与从臂只读预检，按现场停放位置规划")
    run = modes.add_parser("run", allow_abbrev=False, help="双摄与从臂，须输入确认口令才上力")
    for hardware in (preview, run):
        hardware.add_argument(
            "--act-slots", action="store_true",
            help="闭环 S 与原版 0704 空位取放，按 --blocks 处理 1–4 块。每块须确认 PICK。",
        )
        hardware.add_argument(
            "--show-top",
            action="store_true",
            help="共享主摄画面并显示盒口和方块。Q 只关窗口，终端 Ctrl+C 中止",
        )
    run.add_argument("--execute", action="store_true", required=True, help="明确请求真机运动，仍需现场确认")
    driver = run.add_mutually_exclusive_group(required=True)
    driver.add_argument("--scripted", action="store_true", help="几何轨迹代替 ACT，仅适用于 20 mm 方块")
    driver.add_argument("--policy", type=Path, help="本地 S 至 H 的 ACT pretrained_model 目录")
    evaluate.add_argument("--policy", type=Path, required=True, help="本地 pretrained_model 目录")
    for policy in (run, evaluate):
        policy.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for sub in (demo, preview, run):
        sub.add_argument(
            "--refine-s", action="store_true", help="单块 S 纠偏，默认关闭。仅悬停或增量 ACT 单次抓取、取放"
        )
    for sub in (demo, scan, preview, run):
        sub.add_argument(
            "--validation",
            action="store_true",
            help="仅标定验证装盒。实时初检持续等待同批 6/6 帧盒口稳定，Ctrl+C 取消。实机需 --scripted 和口令",
        )
        sub.add_argument(
            "--until",
            choices=("hover", "grasp", "place"),
            default="place",
            help="在 S、H 停住，或投放撤离回起点（默认）",
        )
        sub.add_argument("--opening", type=float, default=20.0, help="悬停指爪开度百分比，默认 20")
        sub.add_argument(
            "--speed",
            type=float,
            choices=(1.0, 1.5, 2.0),
            help="规划速度倍率，默认 2（40°/秒、100 mm/秒），使用 --policy 时默认 1",
        )
        sub.add_argument("--output", type=Path, help="新建的日志目录，不能已存在")
        if sub is not demo:
            sub.add_argument("--round", type=int, default=1, help="主摄标定轮次")
            sub.add_argument("--measurements", type=Path, help="本机 hover_trial.json 路径")
            sub.add_argument("--start", type=Path, help="同机 hover --save-start 文件")
        if sub is not scan:
            sub.add_argument(
                "--blocks", type=int, choices=range(1, 5), default=1, help="处理的方块数量，默认 1"
            )
            sub.add_argument(
                "--retries", type=int, choices=(0, 1), default=0, help="每块确认空抓后的额外尝试次数"
            )
            sub.add_argument("--seconds", type=int, default=25, help="每次抓取最长控制时间，默认 25 秒")
