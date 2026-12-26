# 用途  SO-101 设备、遥操、双摄录像、示教回放、ACT 训练与推理。以下命令按需单独运行。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  直接运行本文件，在命令后指定所需的子命令。无参数时显示用法。
# 配置  configs/DualArmLab/ 下的 so101.yaml 定义设备，teleoperate.yaml 管遥操，train_act.yaml 管训练。
# 帮助  python scripts/DualArmLab/so101.py --help
# 示例  python scripts/DualArmLab/so101.py probe --help
# 说明  check、帮助和默认回放、推理不打开设备。带 --execute 的命令会请求控制真机。
#
# 查看配置和设备路径，不打开串口
# python scripts/DualArmLab/so101.py check
# 只读串口检查
# python scripts/DualArmLab/so101.py probe leader
# python scripts/DualArmLab/so101.py probe follower
# python scripts/DualArmLab/so101.py preflight
# python scripts/DualArmLab/so101.py preflight --watch
# 从臂只读位姿。--state 为离线关节角样例，无此参数时默认读从臂一次
# python scripts/DualArmLab/so101.py pose --state 10 -15 20 45 30 50 --json
# J4 与 FK 独立测量核对、腕摄原图与从臂位姿静态配对。现场操作均只读从臂
# python scripts/DualArmLab/so101.py fk-check --help
# python scripts/DualArmLab/so101.py wrist-capture --help
# python scripts/DualArmLab/so101.py wrist-solve --help
# 工具偏移拟合与主摄标定核对，交接格式见 docs/DualArmLab/视觉标定与机械臂交接.md
# python scripts/DualArmLab/so101.py calibrate-tcp --help
# python scripts/DualArmLab/so101.py calibration-check --calibration-dir examples/DualArmLab/calibration
# 主摄单块悬停，默认只读新一轮方块和停放关节。加 --execute 后输入 HOVER 才移动
# python scripts/DualArmLab/so101.py hover
# 多块抓放。demo 不打开设备，scan 只读主摄，preview 从当前停放姿态只读预演
# python scripts/DualArmLab/so101.py pick demo --blocks 4 --scenario empty-once --retries 1
# python scripts/DualArmLab/so101.py pick scan
# python scripts/DualArmLab/so101.py pick preview --until place
# 校准会写舵机和本机校准文件，仅在需要时选择对应的臂
# python scripts/DualArmLab/so101.py calibrate leader
# python scripts/DualArmLab/so101.py calibrate follower
# 真机遥操作，最高 60 Hz，J6 接触后减小闭合量。清空运动范围，Ctrl+C 停止并请求卸力
# python scripts/DualArmLab/so101.py teleoperate
# 日志  ~/dualarmlab-logs/teleop/，每次遥操作按启动时间保存中文摘要、运动明细和原始 JSONL
# 双摄限时录像，不启动机械臂。测速、联动和真机执行见 docs/DualArmLab/运行与联调.md
# python scripts/DualArmLab/so101.py video --seconds 60
# 人工示教。check 只读，collect 需双摄就绪并在终端确认才启动真机遥操
# python scripts/DualArmLab/so101.py record check
# python scripts/DualArmLab/so101.py record collect --split pilot --cube P1 --box B1
# 离线质检、回读、检查训练参数、加载本地 ACT 模型。替换为本机数据集和模型目录。
# python scripts/DualArmLab/so101.py dataset-check --manifest ~/data/qc.json --frames ~/data/frames.csv
# python scripts/DualArmLab/so101.py replay --root ~/data/demo --episode 0
# python scripts/DualArmLab/so101.py train --root ~/data/demo --dry-run
# python scripts/DualArmLab/so101.py rollout --policy ~/models/pretrained_model --device cpu
"""DualArmLab SO-101 设备、位姿与视觉标定、遥操、双摄录像、示教回放和 ACT 训练与推理。"""

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING or __package__:
    from . import manual_collect, pick
    from .interface import HOVER_TRIAL_SPEEDS
else:
    import manual_collect
    import pick
    from interface import HOVER_TRIAL_SPEEDS


def build_parser() -> argparse.ArgumentParser:
    """构造帮助与参数解析器，不读取配置或连接设备。"""
    parser = argparse.ArgumentParser(
        prog="so101.py",
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "在仓库根目录激活 dualarmlab 后，按需选择一条命令\n"
            "  python scripts/DualArmLab/so101.py check\n"
            "  python scripts/DualArmLab/so101.py probe leader\n"
            "  python scripts/DualArmLab/so101.py preflight --watch\n\n"
            "在子命令后加 --help 查看参数和操作影响，例如\n"
            "  python scripts/DualArmLab/so101.py teleoperate --help"
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)

    def command(name: str, description: str, example: str = "") -> argparse.ArgumentParser:
        return commands.add_parser(
            name,
            allow_abbrev=False,
            help=description,
            description=description,
            epilog=f"示例  python scripts/DualArmLab/so101.py {name}{example}",
        )

    command("check", "查看 YAML、设备路径和校准文件是否存在，不打开设备。")
    probe = command(
        "probe", "只读 J1–J6 位置。从臂另查 J6 型号、固件及六轴状态码、电流和负载原值。", " follower"
    )
    calibrate = command("calibrate", "交互校准一条臂，会写入舵机和本地校准文件。", " follower")
    for sub in (probe, calibrate):
        sub.add_argument("role", choices=("leader", "follower"), help="leader 主臂，follower 从臂")
    preflight = command("preflight", "只读比对两臂姿态、舵机校准和目标范围，不启动力矩。", " --watch")
    preflight.add_argument("--watch", action="store_true", help="只读显示未对齐的关节，最多 45 秒")
    hover = command(
        "hover",
        "主摄定位一个 20 mm 黑方块。保持当前夹爪开度，经示教起点悬停，可选自动回到起点。默认只读。",
        " --execute",
    )
    hover.add_argument("--round", type=int, default=1, help="主摄内参轮次，默认 1")
    hover.add_argument(
        "--measurements", type=Path, help="同机实测索引，默认 ~/Work/DualArmLab/data/hover_trial.json"
    )
    hover.add_argument(
        "--speed",
        type=float,
        choices=tuple(HOVER_TRIAL_SPEEDS),
        default=1.5,
        help="默认 1.5 倍（30°/秒、75 mm/秒），1 倍为 20°/秒、50 mm/秒",
    )
    route = hover.add_mutually_exclusive_group()
    route.add_argument("--start-only", action="store_true", help="只到示教起点并保持，仍核对方块净空")
    route.add_argument("--return-to-start", action="store_true", help="悬停 3 秒后返回本次示教起点并保持")
    hover.add_argument("--start", type=Path, help="本轮使用 --save-start 另存的起点文件")
    mode = hover.add_mutually_exclusive_group()
    mode.add_argument("--save-start", type=Path, help="只读记录当前姿态为新起点，不覆盖已有文件")
    mode.add_argument(
        "--execute", action="store_true", help="输入 HOVER 或 START 执行，托稳后输入 RELEASE 卸力"
    )
    pick.add_commands(
        command("pick", "多块选取、抓取交接、验抓和入框。仅 run --execute 可上力。", " demo --blocks 4")
    )
    pose = command(
        "pose",
        "默认只读从臂一次，输出底座系工具位姿。不给舵机写指令，不打开相机。",
        " --state 10 -15 20 45 30 50 --json",
    )
    source = pose.add_mutually_exclusive_group()
    source.add_argument("--watch", action="store_true", help="连续只读从臂，Ctrl+C 退出")
    source.add_argument("--state", type=float, nargs=6, metavar="Q", help="离线 J1–J5 度、J6 开度百分比")
    source.add_argument("--motion-log", type=Path, help="离线读取本机运动 JSONL 的从臂实测值")
    pose.add_argument("--seq", type=int, help="只取运动日志中指定的 seq")
    pose.add_argument("--tcp", type=Path, help="显式使用 calibrate-tcp 导出的探针或夹持中心偏移 YAML")
    pose.add_argument("--json", action="store_true", help="每帧一行 JSON，矩阵平移以米为单位")

    fk = command(
        "fk-check",
        "检查 J4 模型范围或独立量具实测误差。仅 --collect 只读已卸力的从臂，不连接相机。",
        " --motion-log ~/dualarmlab-logs/teleop/本次日志.jsonl",
    )
    inputs = fk.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--motion-log", type=Path, help="离线统计单份运动 JSONL 的 J4 和模型越界区间")
    inputs.add_argument("--collect", type=Path, metavar="CSV", help="按独立参考点表逐行提示，回车只读采样")
    inputs.add_argument("--samples", type=Path, help="离线复算 --collect 保存的 JSONL")
    fk.add_argument("--probe", type=Path, help="核对 XYZ 时提供同批 calibrate-tcp --kind probe 文件")
    fk.add_argument("--output", type=Path, help="--collect 的新 JSONL 文件，默认保存到本机 C01 目录")
    fk.add_argument("--max-error-deg", type=float, help="独立 J4 参考角最大绝对误差上限（度）")
    fk.add_argument("--max-error-mm", type=float, help="独立探针参考点最大三维误差上限（毫米）")
    fk.add_argument("--json", action="store_true", help="输出可复核的 JSON 报告")

    wrist = command(
        "wrist-capture",
        "只读已卸力的从臂和腕摄。使用视觉组内参轮次在线识板，或手填机位和板号独立采集。"
        "新会话中仅 J4 越界时单独存诊断，不计入正式组。--report 只读文件。",
        " --round 1 --session W01",
    )
    wrist.add_argument("--round", type=int, help="视觉组腕摄内参轮次，配合 --session 使用")
    wrist.add_argument("--session", help="固定板会话名，沿用视觉组的采集目录和进度")
    wrist.add_argument("--output-dir", type=Path, help="新的采集目录，默认在本机标定目录下按时间创建")
    wrist.add_argument("--calibration-id", help="主摄交接批次。独立采集默认 C01，视觉组会话可在求解时指定")
    wrist.add_argument("--camera-id", help="腕摄机位标识，和 wrist_intrinsics.yaml 一致")
    wrist.add_argument("--board-id", help="固定标定板版号，须与视觉组的板点表一致")
    wrist.add_argument("--count", type=int, default=25, help="独立采集组数，默认 25（20 组拟合、5 组留出）")
    wrist.add_argument(
        "--max-skew-ms", type=float, default=20, help="最近实测状态与图像的最大时差，默认 20 ms"
    )
    wrist.add_argument("--no-preview", action="store_true", help="关闭预览，在终端回车采样")
    wrist.add_argument("--report", type=Path, metavar="DIR", help="离线复核会话目录的正式配对和 J4 诊断")

    solve = command(
        "wrist-solve",
        "用视觉组腕摄内参和已保存的配对离线求解 T_tool_wrist，不打开相机或串口。",
        ' --round 1 --session W01 --calibration-id "$BATCH"',
    )
    solve.add_argument("--round", type=int, required=True, help="视觉组腕摄内参轮次")
    source = solve.add_mutually_exclusive_group(required=True)
    source.add_argument("--session", help="同轮固定板会话名")
    source.add_argument(
        "--pairs-dir", type=Path, help="包含 pairs.jsonl 和原图的采集目录，也可读取旧 P01 布局"
    )
    solve.add_argument("--calibration-id", required=True, help="同批主摄交接文件中的 calibration_id")
    for sub in (pose, solve):
        sub.add_argument(
            "--j3-offset-deg", type=float, help="诊断用，模型 J3 = 反馈 + 偏差（度），不改变实测值与限位"
        )

    tcp = command(
        "calibrate-tcp",
        "同一固定点多姿态拟合工具偏移。仅 --collect 只读串口，永不改写舵机校准。",
        " --samples examples/DualArmLab/calibration/pivot.jsonl --kind probe",
    )
    method = tcp.add_mutually_exclusive_group(required=True)
    method.add_argument("--samples", type=Path, help="离线读取同一点的多行 pose --json 记录")
    method.add_argument("--collect", action="store_true", help="交互只读从臂，静止后按回车采样")
    tcp.add_argument(
        "--kind", choices=("probe", "tcp"), required=True, help="探针尖端 probe 或固定开度夹持中心 tcp"
    )
    tcp.add_argument("--output", type=Path, help="另存偏移 YAML，禁止覆盖。默认仅打印")
    tcp.add_argument(
        "--opening-tolerance", type=float, default=2.0, help="相对标定开度的容差，默认 2 个百分点"
    )
    tcp.add_argument("--max-error-mm", type=float, help="固定点最大残差上限，超出不保存")

    geometry = command(
        "calibration-check",
        "离线检查标定文件、主摄投影和独立点误差，不打开设备。",
        " --calibration-dir examples/DualArmLab/calibration",
    )
    geometry.add_argument("--calibration-dir", type=Path, help="版本目录，默认 ~/dualarmlab-calibration/C01")
    geometry.add_argument(
        "--pixel", type=float, nargs=2, metavar=("U", "V"), help="主摄原图像素，须给出 --height-mm"
    )
    geometry.add_argument(
        "--image-wh",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="主摄原图宽高，非 640×480 的像素和验证批次必填",
    )
    geometry.add_argument("--height-mm", type=float, help="目标平面沿桌面法向的高度（毫米）")
    geometry.add_argument(
        "--validation", type=Path, help="独立验证 CSV，默认读取版本目录内存在的 validation.csv"
    )
    geometry.add_argument(
        "--max-error-mm", type=float, help="验证点最大 XY 误差，板点模式为最大三维残差，超出退出码为 1"
    )
    geometry.add_argument("--board-pairs", type=Path, help="独立模式，仅从同名点 CSV 拟合 T_base_board")
    geometry.add_argument("--json", action="store_true", help="输出 JSON 及逐点结果")
    command(
        "teleoperate",
        "检查通过后原位上力，最高 60 Hz。J1–J5 默认直接跟随，J6 检测接触后减小闭合量，手柄回松释放。"
        "起始偏差可能引起快速运动。"
        "执行前支撑从臂并远离运动范围，Ctrl+C 停止并请求卸力。"
        "逐帧记录从臂 J1–J6 的电流、负载和状态码。中文摘要、运动明细和原始日志自动保存到 ~/dualarmlab-logs/teleop/",
    )
    manual_collect.add_commands(
        command("record", "人工示教检查、采集、导入、标注、质检和导出。只有 collect 启动真机。", " check")
    )
    video = command("video", "双摄独立录像或测速。默认不启动机械臂。", " --seconds 60")
    video.add_argument("--no-preview", action="store_true", help="不打开预览窗口")
    video.add_argument("--teleop", action="store_true", help="录像就绪后等待终端手动确认，再启动真实遥操")
    video.add_argument(
        "--measure-only", action="store_true", help="只测新帧，保存时间戳并输出统计，不编码视频"
    )
    video.add_argument("--seconds", type=int, help="录像或测速秒数，最少 3 秒，不与 --teleop 同用")
    video.add_argument("--report", type=Path, help="只分析已有双摄目录中的时间戳，不打开设备")
    video.add_argument("--motion-log", type=Path, help="配合 --report 统计同次遥操 JSONL 的配对情况")

    check = command(
        "dataset-check",
        "离线核对 ACT 阶段、来源、划分、裁剪和动作窗口。只读本地索引，不打开设备。",
        " --manifest ~/data/qc.json --frames ~/data/frames.csv",
    )
    check.add_argument("--manifest", type=Path, required=True, help="原始轨迹及派生集清单 JSON")
    check.add_argument("--frames", type=Path, required=True, help="裁剪后的逐帧来源映射 CSV")
    check.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        metavar=("ID", "DIR"),
        help="直接核对派生数据集 ID 和本地 LeRobot v3 根目录，可重复指定",
    )
    check.add_argument("--chunk-size", type=int, help="ACT 动作窗口长度，默认取 train_act.yaml")
    check.add_argument("--json", action="store_true", help="向标准输出打印 JSON 报告")

    train = command(
        "train", "使用本地标准数据和 LeRobot 原生训练程序训练 ACT。", " --root ~/data/demo --dry-run"
    )
    train.add_argument("--root", type=Path, required=True, help="本地 LeRobotDataset 根目录")
    train.add_argument("--output-dir", type=Path, help="新训练目录，默认在 ~/dualarmlab-models/ 下按时间创建")
    train.add_argument("--steps", type=int, help="覆盖 train_act.yaml 中的优化步数")
    train.add_argument("--batch-size", type=int, help="每批样本数")
    train.add_argument("--num-workers", type=int, help="数据读取子进程数，设 0 时只用主进程")
    train.add_argument("--device", choices=("cpu", "cuda"), help="覆盖训练设备")
    train.add_argument("--dry-run", action="store_true", help="检查数据集元信息和训练参数，打印命令后退出")

    replay = command("replay", "默认离线回读指定集，逐帧检查六轴请求。", " --root ~/data/demo --episode 0")
    replay.add_argument("--root", type=Path, required=True, help="本地 LeRobotDataset 根目录")
    replay.add_argument("--episode", type=int, required=True, help="从 0 开始的示教编号，只回放这一集")
    rollout = command(
        "rollout", "默认用合成输入验证本地 ACT 模型和处理器。", " --policy ~/models/pretrained_model"
    )
    rollout.add_argument("--policy", type=Path, required=True, help="本地 pretrained_model 目录")
    rollout.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="默认 cuda")
    rollout.add_argument("--samples", type=int, default=1, help="离线预热后推理次数，默认 1 次")
    rollout.add_argument("--seconds", type=int, help="真机执行的最长秒数，仅 --execute 时必填")
    for sub in (replay, rollout):
        sub.add_argument(
            "--execute", action="store_true", help="终端二次确认后启动真机，Ctrl+C 停止并请求卸力"
        )
    return parser


def _handeye(args: argparse.Namespace) -> None:
    """保留视觉组模块入口。直接运行 so101.py 时也从仓库根目录加载同一套标定代码。"""
    collect = args.action == "wrist-capture"
    if collect:
        if args.round is None or not args.session:
            raise ValueError("视觉组采集需同时填写 --round 和 --session")
        if (
            args.report
            or args.camera_id
            or args.board_id
            or args.output_dir
            or args.count != 25
            or args.max_skew_ms != 20
        ):
            raise ValueError("视觉组会话使用本轮相机与板配置，独立采集参数或 --report 请单独使用")
    cmd = [
        sys.executable,
        "-m",
        "scripts.DualArmLab.calibration.handeye",
        "collect" if collect else "solve",
        "--round",
        str(args.round),
    ]
    if args.session is not None:
        cmd.extend(["--session", args.session])
    else:
        cmd.extend(["--pairs-dir", str(args.pairs_dir.expanduser().resolve())])
    if args.calibration_id is not None:
        cmd.extend(["--calibration-id", args.calibration_id])
    if not collect and args.j3_offset_deg is not None:
        cmd.extend(["--j3-offset-deg", str(args.j3_offset_deg)])
    if collect and not args.no_preview:
        cmd.append("--gui")
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def main(
    argv: list[str] | None = None, *, video_id: str | None = None, video_ready: Callable[[], bool] | None = None
) -> Path | None:
    """先解析参数，再按命令加载依赖。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.action in ("pose", "calibrate-tcp"):
            if args.action == "pose" and args.seq is not None and (not args.motion_log or args.seq < 1):
                parser.error("--seq 必须为正整数且需同时指定 --motion-log")
            if TYPE_CHECKING or __package__:
                from . import pose
            else:
                import pose
            pose.run(args)
        elif args.action == "pick":
            if __name__ == "__main__":
                os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            if not __package__:
                sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from scripts.DualArmLab.pick import cli

            cli.run(args)
        elif args.action == "hover":
            if args.save_start and (args.start or args.start_only or args.return_to_start):
                parser.error("--save-start 只采集姿态，不能同时选择或前往起点")
            # 和视觉标定入口一样，从项目根目录加载包，保留现场终端输入。
            cmd = [
                sys.executable,
                "-m",
                "scripts.DualArmLab.hover_trial",
                "--resample",
                str(args.speed),
                "--round",
                str(args.round),
            ]
            if args.measurements is not None:
                cmd.extend(["--measurements", str(args.measurements.expanduser().resolve())])
            if args.start_only:
                cmd.append("--start-only")
            if args.return_to_start:
                cmd.append("--return-to-start")
            if args.start:
                cmd.extend(["--start", str(args.start.expanduser().resolve())])
            if args.save_start:
                cmd.extend(["--save-start", str(args.save_start.expanduser().resolve())])
            if args.execute:
                cmd.append("--execute")
            root = Path(__file__).resolve().parents[2]
            if __name__ == "__main__":
                # 现场终端只保留控臂进程，Ctrl+C 直接走执行器的卸力清理。
                os.chdir(root)
                os.execv(sys.executable, cmd)
            result = subprocess.run(cmd, cwd=root, check=False)
            if result.returncode:
                raise SystemExit(result.returncode)
        elif args.action == "fk-check":
            if TYPE_CHECKING or __package__:
                from . import fk_check
            else:
                import fk_check
            fk_check.run(args)
        elif args.action == "wrist-solve" or (
            args.action == "wrist-capture" and (args.round is not None or args.session is not None)
        ):
            _handeye(args)
        elif args.action == "wrist-capture":
            if args.calibration_id is None:
                args.calibration_id = "C01"
            if TYPE_CHECKING or __package__:
                from . import wrist_capture
            else:
                import wrist_capture
            wrist_capture.run(args)
        elif args.action == "calibration-check":
            if TYPE_CHECKING or __package__:
                from . import calibration_check
            else:
                import calibration_check
            calibration_check.run(args)
        elif args.action == "record":
            manual_collect.run(args)
        elif args.action == "video":
            if args.report:
                if args.teleop or args.measure_only or args.seconds is not None or args.no_preview:
                    parser.error("--report 仅可配合 --motion-log")
                if TYPE_CHECKING or __package__:
                    from .video_stats import report
                else:
                    from video_stats import report
                report(args.report.expanduser(), args.motion_log.expanduser() if args.motion_log else None)
                return
            if args.motion_log:
                parser.error("--motion-log 需同时指定 --report")
            if args.teleop and (args.measure_only or args.seconds is not None):
                parser.error("--teleop 需要持续录像，不能与 --measure-only 或 --seconds 同用")
            if args.seconds is not None and args.seconds < 3:
                parser.error("--seconds 至少为 3 秒")
            if TYPE_CHECKING or __package__:
                from . import record_video
            else:
                import record_video
            return record_video.run(args)
        elif args.action == "dataset-check":
            if TYPE_CHECKING or __package__:
                from . import dataset_check
            else:
                import dataset_check
            dataset_check.run(args)
        elif args.action == "train":
            if TYPE_CHECKING or __package__:
                from . import training
            else:
                import training
            training.run(args)
        elif args.action in ("replay", "rollout"):
            if args.action == "rollout" and args.samples < 1:
                parser.error("--samples 应为正整数")
            if args.action == "rollout" and (
                args.execute != (args.seconds is not None) or args.execute and args.seconds <= 0
            ):
                parser.error("真机 rollout 必须同时提供 --execute 和正整数 --seconds")
            if __name__ == "__main__":
                # 本地缺文件时，禁止原生数据集读取器退回 Hub 补下载。只改变本次命令的进程环境。
                os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            if TYPE_CHECKING or __package__:
                from . import rollout
            else:
                import rollout
            rollout.run(args)
        else:
            if TYPE_CHECKING or __package__:
                from . import devices
            else:
                import devices
            devices.run(args, video_id=video_id, video_ready=video_ready)
    except KeyboardInterrupt:
        if args.action in ("fk-check", "wrist-capture", "pick"):
            parser.exit(130, f"{args.action} 已中止。已保存的样本可离线复核。\n")
        if args.action != "pose" or not args.json:
            print("操作已中止。")
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.TimeoutExpired, yaml.YAMLError) as exc:
        parser.exit(1, f"{args.action} 已停止。{exc}\n")


if __name__ == "__main__":
    main()
