# 用途  采集同一固定板的腕摄原图和从臂位姿，离线求解腕摄到工具的变换。
# 环境  仓库根目录，conda activate dualarmlab。先完成对应轮次的腕摄内参标定。
# 入口  so101.py wrist-capture / wrist-solve 或 python -m scripts.DualArmLab.calibration.handeye
# 帮助  python -m scripts.DualArmLab.calibration.handeye --help
# 示例  python -m scripts.DualArmLab.calibration.handeye solve --round 1 --session W01 --calibration-id "$BATCH"
# 说明  collect 仅打开腕摄和已卸力的从臂。solve 只读采集文件，另建结果目录。
"""固定板手眼标定。T_A_B 把 B 系坐标转换到 A 系，平移单位为米。"""

import argparse
import hashlib
import re
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from .. import wrist_capture, wrist_pairs
from ..geometry import BASE, TOOL, VERSION, numbers, transform
from ..joints import joint_label
from ..wrist_pairs import FIT, TOTAL
from . import board, capture, core, visual
from .handoff import camera_id
from .visual import need


def difference(a, b):
    rotation = a[:3, :3].T @ b[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000), float(angle)


def fk_row(row: dict, *, synthetic: bool = False) -> tuple[np.ndarray, tuple]:
    wrist_pairs.require_formal(row)
    return _fk_data(row, synthetic=synthetic)


def _fk_data(row: dict, *, synthetic: bool = False) -> tuple[np.ndarray, tuple]:
    need(
        type(row["version"]) is int
        and row["version"] == VERSION
        and row["source"] == ("synthetic" if synthetic else "follower")
        and row["base_frame"] == BASE
        and row["tool_frame"] == TOOL
        and row["length_unit"] == "m",
        "需要团队从臂 base_link 到 gripper_frame_link 的米制 FK",
    )
    need(type(row["t_state_ns"]) is int and row["t_state_ns"] > 0, "缺少实测时间")
    identity = tuple(row[k] for k in ("arm_id", "model_sha256", "servo_calibration_sha256"))
    need(all(isinstance(v, str) and v for v in identity), "缺少从臂或校准标识")
    tool = transform(row["T_base_tool"], "T_base_tool")
    need(np.linalg.norm(tool[:3, 3]) < 1, "从臂位置超出 SO-101 工作尺度，请检查米与毫米")
    return tool, identity


def stationary(before: dict, after: dict, t_image: int, *, synthetic: bool = False) -> tuple:
    wrist_pairs.require_formal(before)
    wrist_pairs.require_formal(after)
    return _check_motion(before, after, t_image, synthetic=synthetic)


def _check_motion(before: dict, after: dict, t_image: int, *, synthetic: bool = False) -> tuple:
    a, ida = _fk_data(before, synthetic=synthetic)
    b, idb = _fk_data(after, synthetic=synthetic)
    need(ida == idb, "采集期间从臂或零位标识发生变化")
    t0, t1 = before["t_state_ns"], after["t_state_ns"]
    need(
        type(t_image) is int and t0 <= t_image <= t1 and 0 < t1 - t0 <= 1_000_000_000,
        "图像不在有效的两次 FK 读数之间",
    )
    distance, angle = difference(a, b)
    need(distance <= 1.0 and angle <= 0.5, f"姿态未停稳，变化 {distance:.2f} mm / {angle:.2f}°")
    return a, ida


def estimate(tool, wrist, *, fit_count: int | None = None):
    """仅用拟合组求解外参和参考板位姿。旧清单按原先的留出划分复算。"""
    if fit_count is None:
        need(len(tool) == len(wrist) == TOTAL, "需 20 组求解和另 5 组留出验证")
        fit_count = FIT
    need(len(tool) == len(wrist) and 3 <= fit_count < len(tool), "需至少 3 组求解和独立留出组")
    g = np.stack([transform(x, "T_base_tool") for x in tool])
    c = np.stack([transform(x, "T_wrist_board") for x in wrist])
    need(np.all(c[:, 2, 3] > 0), "标定板必须在腕摄前方")
    for i, a in enumerate(g):
        for j, b in enumerate(g[:i]):
            distance, angle = difference(a, b)
            need(distance > 1 or angle > 0.5, f"第 {i + 1} 组与第 {j + 1} 组姿态重复")
    train = g[:fit_count]
    rotvecs = np.array([cv2.Rodrigues(train[0, :3, :3].T @ row[:3, :3])[0].ravel() for row in train])
    axes = np.linalg.svd(rotvecs, compute_uv=False)
    need(axes[1] > np.deg2rad(10), "转动方向不足，请包含至少两个不平行转轴")
    rot, trans = cv2.calibrateHandEye(
        train[:, :3, :3].copy(),
        train[:, :3, 3].copy(),
        c[:fit_count, :3, :3].copy(),
        c[:fit_count, :3, 3].copy(),
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    x = np.eye(4)
    x[:3, :3] = rot
    x[:3, 3] = trans.ravel()
    x = transform(x, "T_tool_wrist")
    poses = g @ x @ c
    mean = np.eye(4)
    u, _, vt = np.linalg.svd(poses[:fit_count, :3, :3].sum(axis=0))
    mean[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    mean[:3, 3] = poses[:fit_count, :3, 3].mean(axis=0)

    def metrics(items, first):
        errors = np.array([difference(mean, t) for t in items])
        return {
            "count": len(items),
            "translation_rms_mm": float(np.sqrt(np.mean(errors[:, 0] ** 2))),
            "translation_max_mm": float(errors[:, 0].max()),
            "rotation_rms_deg": float(np.sqrt(np.mean(errors[:, 1] ** 2))),
            "rotation_max_deg": float(errors[:, 1].max()),
            "rows": [
                {"id": i, "translation_mm": float(d), "rotation_deg": float(a)}
                for i, (d, a) in enumerate(errors, first)
            ],
        }

    report = {
        "method": "CALIB_HAND_EYE_PARK",
        "T_base_board_reference": mean.tolist(),
        "fit": metrics(poses[:fit_count], 1),
        "held_out": metrics(poses[fit_count:], fit_count + 1),
        "physical_accuracy_verified": False,
        "status": "diagnostic_only",
    }
    return x, report


def observe(image, intr):
    detection = visual.detect(image, intr)
    pose = visual.solve(detection, intr)
    t = np.array(pose["T_camera_from_board"])
    t[:3, 3] /= 1000
    return t, pose["rms_px"]


def pair(read, sample, intr, *, legacy: bool = False):
    from ..pose import read_window

    # 旧 Pxx 会话沿用前后两次 FK。新会话与 so101.py 一样记录完整静止窗口。
    before = [sample()] if legacy else read_window(sample)
    read()
    first = read()
    near = [] if legacy else [sample()]
    image = read()
    stamp = time.perf_counter_ns()
    after = [sample()] if legacy else read_window(sample)
    if legacy:
        tool, _ = stationary(before[0], after[-1], stamp)
        row = {"before": before[0], "after": after[-1], "t_image_available_ns": stamp, "length_unit": "m"}
    else:
        # 新会话先按整个窗口分类。诊断也必须通过首尾位姿、时序和识板检查。
        row = wrist_capture.paired_state(before + near + after, stamp, diagnose_j4=True)
        _, identity = _check_motion(before[0], after[-1], stamp)
        tool, nearest_identity = _fk_data(row)
        need(nearest_identity == identity, "采集期间从臂或零位标识发生变化")
    first_points = visual.detect(first, intr)["points"]
    points = visual.detect(image, intr)["points"]
    need(np.linalg.norm(first_points - points, axis=1).max() <= 2, "五圆位置不稳定")
    t, rms = observe(image, intr)
    return image, tool, {**row, "T_wrist_board": t.tolist(), "rms_px": rms}


def _legacy_pairs(folder, intr, digest):
    tool, wrist, inputs = [], [], []
    seen = set()
    identity = None
    first = None
    for i in range(1, TOTAL + 1):
        path = folder / f"P{i:02d}"
        if not path.exists():
            need(not any((folder / f"P{j:02d}").exists() for j in range(i + 1, TOTAL + 1)), "组次不连续")
            break
        row = core.read_yaml(path / "pair.yaml")
        need(
            row["id"] == i
            and row["split"] == ("fit" if i <= FIT else "held_out")
            and row["K_sha256"] == digest
            and row["length_unit"] == "m",
            "组次、内参或单位不一致",
        )
        image_path = path / "raw.png"
        sha = core.digest(image_path)
        need(sha == row["image_sha256"] and sha not in seen, "原图已变化或重复使用")
        seen.add(sha)
        image = cv2.imread(str(image_path))
        need(image is not None and image.shape[:2] == (480, 640), "须使用 640×480 原图")
        a, who = stationary(
            row["before"], row["after"], row["t_image_available_ns"], synthetic=intr["synthetic"]
        )
        if identity is None:
            identity = who
            first = row["before"]
        need(who == identity, "从臂、模型或舵机校准发生变化")
        b, rms = observe(image, intr)
        need(
            np.allclose(b, transform(row["T_wrist_board"], "T_wrist_board"), atol=1e-5, rtol=0),
            "板位姿复算不一致",
        )
        tool.append(a)
        wrist.append(b)
        inputs.append(
            {"id": i, "image_sha256": sha, "fk_pair_sha256": core.digest(path / "pair.yaml"), "rms_px": rms}
        )
    return tool, wrist, inputs, first


def _check_profile(row: dict, intr: dict, digest: str, batch: str | None) -> None:
    """独立采集按机位、板和成像模式核对，带内参采集还核对原文件摘要。"""
    need(row["camera_id"] == camera_id(intr), "腕摄 camera_id 与该轮内参不一致")
    need(row["board_id"] == board.GEOMETRY["board_id"], "标定板 board_id 与五圆板定义不一致")
    need(row.get("fourcc") == intr["fourcc"] and row["image_wh"] == intr["image_size"], "腕摄成像模式不一致")
    if "K_sha256" in row:
        need(row["K_sha256"] == digest, "腕摄内参文件已更换")
    if "board_sha256" in row:
        need(row["board_sha256"] == intr["board_sha256"], "标定板文件已更换")
    if "printed_center_distance_mm" in row:
        need(board.printed_center_distance(row) == board.printed_center_distance(intr), "标定板实测尺寸不同")
    if row.get("batch_pending") is True:
        need(
            row.get("K_sha256") == digest and row["calibration_id"] == intr.get("setup_id"),
            "未绑定会话的腕摄轮次不符",
        )
    elif batch is not None:
        need(row["calibration_id"] == batch, "采集批次与主摄 calibration_id 不一致")


def _session(
    folder: Path, intr: dict, digest: str, batch: str | None = None, *, j3_offset_deg: float | None = None
) -> tuple:
    if not (folder / "pairs.jsonl").exists():
        need(j3_offset_deg is None, "J3 候选求解需要含原始关节反馈的 pairs.jsonl")
        return _legacy_pairs(folder, intr, digest)
    fk = None
    if j3_offset_deg is not None:
        from ..pose import FollowerFK

        need(not intr["synthetic"], "J3 候选求解仅用于实测配对")
        fk = FollowerFK()
    tools, wrist, inputs = [], [], []
    seen = set()
    first = None
    for row, image, line_hash in wrist_pairs.iter_pairs(folder):
        if first is None:
            first = row
            _check_profile(row, intr, digest, batch)
        try:
            a, _ = fk_row(row, synthetic=intr["synthetic"])
            if fk is not None and j3_offset_deg is not None:
                candidate = fk.j3_candidate(row, j3_offset_deg)
                a = transform(candidate["T_base_tool"], "候选 T_base_tool")
            sha = row["image_sha256"]
            need(sha not in seen, "重复使用同一张原图")
            seen.add(sha)
            b, rms = observe(image, intr)
            if "T_wrist_board" in row:
                need(
                    np.allclose(b, transform(row["T_wrist_board"], "T_wrist_board"), atol=1e-5, rtol=0),
                    "板位姿复算不一致",
                )
        except (ValueError, cv2.error) as exc:
            raise ValueError(f"{row['image_file']}。{exc}") from exc
        tools.append(a)
        wrist.append(b)
        inputs.append(
            {
                "id": row["sample_id"],
                "split": row["split"],
                "image_file": row["image_file"],
                "image_sha256": sha,
                "fk_pair_sha256": line_hash,
                "rms_px": rms,
                "t_image_available_ns": row["t_image_available_ns"],
                "t_state_ns": row["t_state_ns"],
                "delta_ms": row["delta_ms"],
            }
        )
    return tools, wrist, inputs, first


def read_pairs(folder: Path, intr: dict, digest: str) -> tuple:
    """兼容原有视觉组调用，支持新清单和旧 P01…P25 目录。"""
    tools, wrist, inputs, _ = _session(folder, intr, digest)
    return tools, wrist, inputs


def joint_status(row: dict, limits: dict, *, outside_only: bool = False) -> str:
    """Use the same ordered J1–J5 limits as the live FK instance, in degrees."""
    parts = []
    for (name, (low, high)), value in zip(limits.items(), row["state"][:5], strict=True):
        label = joint_label(name)
        outside = label in row["outside_model"]
        if outside_only and not outside:
            continue
        flag = " 超限" if outside else ""
        parts.append(f"{label} {value:+.2f}° [{low:.2f}°, {high:.2f}°]{flag}")
    return "  |  ".join(parts)


def j4_diagnostic_allowed(folder: Path, row: dict) -> bool:
    """只对新格式的手动采集开放 J4 诊断，旧会话仍按原规则续采。"""
    return row["outside_model"] == ["J4"] and not (folder / "P01" / "pair.yaml").exists()


def save_pair(
    folder, tools, read, checked_sample, intr, digest, *, batch: str | None = None, fps: int = 30
) -> str:
    """Both interfaces acquire fresh frames between FK samples. Preview pixels never enter the dataset."""
    i = len(tools) + 1
    need(i <= TOTAL, "已采满 25 组")
    legacy = (folder / "P01" / "pair.yaml").exists()
    image, tool, row = pair(read, checked_sample, intr, legacy=legacy)
    if not legacy:
        previous = wrist_pairs.read_pairs(folder) if tools else []
        need(len(previous) == len(tools), "采集进度发生变化，请重新打开该会话")
        if previous:
            need(fk_row(previous[0])[1] == _fk_data(row)[1], "从臂或校准已更换")
            need(row["window_ns"][0] > previous[-1]["window_ns"][-1], "本机时钟回退，请使用新会话")
        row.update(
            **wrist_pairs.sample_info(i),
            calibration_id=batch or intr["setup_id"],
            batch_pending=batch is None,
            camera_id=camera_id(intr),
            fps=fps,
            fourcc=intr["fourcc"],
            K_sha256=digest,
            board_id=board.GEOMETRY["board_id"],
            board_sha256=intr["board_sha256"],
            printed_center_distance_mm=board.printed_center_distance(intr),
        )
        if "window_outside_model" in row:
            return wrist_capture.save_diagnostic(folder, row, image)
    for old in tools:
        d, angle = difference(old, tool)
        need(d > 1 or angle > 0.5, "姿态与已采样本重复")
    sha = hashlib.sha256(cv2.imencode(".png", image)[1].tobytes()).hexdigest()
    if not legacy:
        need(all(r["image_sha256"] != sha for r in previous), "采集帧重复")
        wrist_capture.save_pair(folder, row, image)
    else:
        previous_fk = core.read_yaml(folder / "P01" / "pair.yaml")["before"]
        need(fk_row(previous_fk)[1] == fk_row(row["before"])[1], "从臂或校准已更换")
        _save_legacy(folder, i, image, row, digest, sha)
    tools.append(tool)
    return f"已保存 {i}/25，板重投影 RMS {row['rms_px']:.3f} px"


def _save_legacy(folder: Path, i: int, image: np.ndarray, row: dict, digest: str, sha: str) -> None:
    """只在原 Pxx 会话内续采，避免重写历史样本或混用布局。"""
    need(not any(core.digest(p) == sha for p in folder.glob("P*/raw.png")), "采集帧重复")
    split = "fit" if i <= FIT else "held_out"
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp) / "pair"
        staging.mkdir()
        capture.save_png(staging / "raw.png", image)
        row.update(id=i, split=split, K_sha256=digest, image_sha256=core.digest(staging / "raw.png"))
        core.write_yaml(staging / "pair.yaml", row)
        staging.rename(folder / f"P{i:02d}")


def collect(folder, setup, intr, digest, *, gui: bool = False, batch: str | None = None):
    from ..pose import FollowerFK, read_follower

    need(intr.get("synthetic") is False and core.camera_role(intr) == "wrist", "只接受本机腕摄实测内参")

    tools, _, _, first = _session(folder, intr, digest, batch)
    need(len(tools) < TOTAL, "已采满 25 组，请运行 solve")
    if first and "sample_id" in first:
        need(
            first.get("K_sha256") == digest
            and first.get("fit_count") == FIT
            and first["planned"] == TOTAL
            and first.get("fps") == setup["fps"],
            "请用原采集入口和配置续采",
        )
        # 沿用第一组的绑定状态。未绑定的会话统一在求解时填写主摄批次。
        batch = None if first.get("batch_pending") else first["calibration_id"]
    save = partial(save_pair, batch=batch, fps=setup["fps"])
    if gui:
        from .handeye_gui import run

        run(folder, setup, intr, digest, tools, FollowerFK(), read_follower, save)
        return
    print("先固定五圆板。腕摄须刚性安装在 gripper_frame_link 上，与工具同转。全程托稳已卸力从臂。")
    if input("确认安装、板位、底座均未变化，允许手动示教，输入 y 开始只读采样 > ").strip().lower() != "y":
        return
    folder.mkdir(parents=True, exist_ok=True)
    fk = FollowerFK()
    with read_follower(fk, manual=True) as sample, visual.stream(setup, intr) as (read, _):

        def checked_sample() -> dict:
            row = sample()
            if row["outside_model"] and not j4_diagnostic_allowed(folder, row):
                detail = joint_status(row, fk.limits, outside_only=True)
                raise ValueError(f"关节超出 FK 模型范围，{detail}。换姿态后可按 p 查看。")
            return row

        while len(tools) < TOTAL:
            i = len(tools) + 1
            split = wrist_pairs.sample_info(i)["split"]
            command = (
                input(f"[{i}/25 {split}] 停稳，五圆和 ID7 入镜。回车采样，p 看关节，q 退出 > ")
                .strip()
                .lower()
            )
            if command == "q":
                return
            try:
                if command == "p":
                    print("只读预览，未采样。当前角度与 FK 模型范围")
                    row = sample()
                    print(joint_status(row, fk.limits))
                    if j4_diagnostic_allowed(folder, row):
                        print("仅 J4 越界，按回车将采集诊断样本，不计入正式组")
                    continue
                if command:
                    print("请输入 p 或 q，直接回车才采样。")
                    continue
                print(save(folder, tools, read, checked_sample, intr, digest))
            except ValueError as exc:
                print("未保存。", exc)
                continue


def deliver(folder: Path, intr: dict, digest: str, batch: str, *, j3_offset_deg: float | None = None) -> Path:
    need(isinstance(batch, str) and bool(batch.strip()), "填写与主摄相同的 calibration_id")
    need(core.camera_role(intr) == "wrist" and type(intr["synthetic"]) is bool, "腕摄角色或来源不明确")
    capture.require_live_size(intr["image_size"])
    tool, wrist, inputs, first = _session(folder, intr, digest, batch.strip(), j3_offset_deg=j3_offset_deg)
    need(first is not None, "未找到清单或 P01 配对，请核对会话目录")
    manifest = "sample_id" in first
    if manifest:
        need(len(inputs) == first["planned"], f"采集不完整，已保存 {len(inputs)}/{first['planned']} 组")
        fit = sum(r["split"] == "fit" for r in inputs)
        x, report = estimate(tool, wrist, fit_count=fit)
    else:
        x, report = estimate(tool, wrist)

    common = {
        "version": VERSION,
        "camera": "wrist",
        "camera_id": camera_id(intr),
        "source": "synthetic" if intr["synthetic"] else "real",
        "calibration_id": batch.strip(),
        "image_wh": [640, 480],
        "fourcc": intr["fourcc"],
    }
    camera = {
        **common,
        "model": "opencv_pinhole",
        "pixel_space": "raw",
        "K": numbers(intr["camera_matrix"], (3, 3), "K").tolist(),
        "D": numbers(intr["distortion_coefficients"], (5,), "D").tolist(),
        "source_sha256": digest,
    }
    extr = {
        **common,
        "tool_frame": TOOL,
        "length_unit": "m",
        "T_tool_wrist": x.tolist(),
        "physical_accuracy_verified": False,
        "status": "calibrated_unvalidated",
    }
    report.update(
        common,
        base_frame=BASE,
        tool_frame=TOOL,
        length_unit="m",
        inputs=inputs,
        input_format="pairs.jsonl" if manifest else "Pxx/pair.yaml",
        K_sha256=digest,
        arm_id=first["arm_id"],
        model_sha256=first["model_sha256"],
        servo_calibration_sha256=first["servo_calibration_sha256"],
        board_sha256=intr["board_sha256"],
        printed_center_distance_mm=board.printed_center_distance(intr),
    )
    # 候选只输出单独的诊断报告，避免正式交接或控制程序误选同名外参。
    if j3_offset_deg is not None:
        report.update(
            j3_offset_deg=float(j3_offset_deg),
            allowed_for_motion=False,
            T_tool_wrist=x.tolist(),
        )
        dest = folder / ("candidate-" + core.stamp())
        with TemporaryDirectory(dir=folder) as tmp:
            staging = Path(tmp) / "candidate"
            core.write_yaml(staging / "j3_handeye.yaml", report)
            staging.rename(dest)
        print(dest)
        print(
            f"仅诊断，J3 偏差 {j3_offset_deg:+g}°，留出 RMS {report['held_out']['translation_rms_mm']:.3f} mm"
        )
        return dest
    dest = folder / ("result-" + core.stamp())
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp) / "result"
        core.write_yaml(staging / "wrist_intrinsics.yaml", camera)
        core.write_yaml(staging / "wrist_to_tool.yaml", extr)
        core.write_yaml(staging / "handeye_errors.yaml", report)
        staging.rename(dest)
    print(dest)
    print("独立验证（固定板一致性，未验收实际定位精度）", report["held_out"])
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "solve"])
    parser.add_argument("--gui", action="store_true", help="采集时显示腕摄画面、关节角度和进度")
    parser.add_argument("--round", type=int, required=True, help="腕摄内参轮次")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--session", help="固定板会话编号，换板位必须新建")
    source.add_argument("--pairs-dir", type=Path, help="离线求解已有采集目录，直接读取 pairs.jsonl 或旧 Pxx")
    parser.add_argument("--calibration-id", help="同批主摄导出的 calibration_id，求解时必填")
    parser.add_argument("--j3-offset-deg", type=float, help="仅离线复算，模型 J3 = 原始反馈 + 偏差（度）")
    args = parser.parse_args()
    if args.j3_offset_deg is not None and (args.action != "solve" or not np.isfinite(args.j3_offset_deg)):
        parser.error("--j3-offset-deg 仅用于 solve，须为有限值")
    if args.session is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.session):
        parser.error("会话名只能含字母、数字、下划线和短横线")
    if args.action == "collect" and args.pairs_dir is not None:
        parser.error("采集请使用 --session，--pairs-dir 只用于离线求解")
    if args.calibration_id is not None and not args.calibration_id.strip():
        parser.error("标定批次不能为空")
    if args.action == "solve" and not args.calibration_id:
        parser.error("求解需 --calibration-id")
    try:
        root, setup, intr, digest = visual.calibration("wrist", args.round)
        capture.require_live_size(setup["image_size"])
        need(intr.get("distortion_order") == ["k1", "k2", "p1", "p2", "k3"], "请检查畸变参数顺序")
        folder = args.pairs_dir.expanduser() if args.pairs_dir else root / "手眼标定" / args.session
        if args.action == "collect":
            print(f"本轮保存到 {folder}", flush=True)
            collect(folder, setup, intr, digest, gui=args.gui, batch=args.calibration_id)
        else:
            deliver(folder, intr, digest, args.calibration_id, j3_offset_deg=args.j3_offset_deg)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        cv2.error,
        yaml.YAMLError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.exit(2, f"未完成。{exc}\n")


if __name__ == "__main__":
    main()
