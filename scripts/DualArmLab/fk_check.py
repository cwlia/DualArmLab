# 用途  复查从臂 J4 越界，使用独立的角度或探针坐标核对 FK，不改限位和校准。
# 环境  在仓库根目录执行 conda activate dualarmlab。现场和样本复算需 kinematics。
# 入口  由 so101.py fk-check 调用，不直接执行本文件。
# 帮助  python scripts/DualArmLab/so101.py fk-check --help
# 示例  python scripts/DualArmLab/so101.py fk-check --collect ~/dualarmlab-calibration/C01/j4.csv
# 说明  仅 --collect 只读已卸力的从臂，回车采样。--samples 和 --motion-log 均离线。
"""现场独立核对。输入参考值来自量具，不用同一批 FK 结果拟合或修正参考坐标。"""

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING or __package__:
    from . import calibration_check as tables, joint_ranges, pose
    from .geometry import BASE, TOOL, VERSION, numbers, read_yaml
    from .vision_calibration import DEFAULT_DIR
else:
    import calibration_check as tables
    import joint_ranges
    import pose
    from geometry import BASE, TOOL, VERSION, numbers, read_yaml
    from vision_calibration import DEFAULT_DIR

Row = dict[str, Any]


def motion_report(path: Path) -> Row:
    """仅核对现有读数，旧日志没有校准指纹时不套用本机校准。"""
    limits = pose.model_limits(pose.MODEL.read_bytes())
    low, high = limits["wrist_flex"]
    values: list[float] = []
    raw: list[int] = []
    outside_raw: list[int] = []
    intervals: list[list[int]] = []
    outside = {f"J{i}": 0 for i in range(1, 6)}
    missing = faulty = unknown = previous = 0
    for frame in pose._rows(path):
        if frame.get("event") != "frame":
            continue
        seq = frame.get("seq")
        if type(seq) is not int or seq <= previous:
            raise ValueError("运动日志 frame 的 seq 必须为递增正整数")
        previous = seq
        status = frame.get("status")
        if status is None:
            unknown += 1
        elif not isinstance(status, dict) or any(status.get(f"J{i}") != 0 for i in range(1, 7)):
            faulty += 1
            continue
        state = pose.frame_state(frame)
        if state is None:
            missing += 1
            continue
        angles = numbers(state, (6,), f"第 {seq} 帧从臂状态")[:5]
        if np.any(np.abs(angles) > 180):
            raise ValueError(f"第 {seq} 帧角度超出单圈，检查是否误用原始刻度")
        flags = joint_ranges.outside_joints(angles, limits)
        for label in flags:
            outside[label] += 1
        q = float(angles[3])
        values.append(q)
        counts = frame.get("follower_raw")
        if isinstance(counts, dict) and type(counts.get("J4")) is int:
            raw.append(counts["J4"])
            if "J4" in flags:
                outside_raw.append(counts["J4"])
        if "J4" in flags:
            if intervals and intervals[-1][-1] == seq - 1:
                intervals[-1][-1] = seq
            else:
                intervals.append([seq, seq])
    if not values:
        raise ValueError("日志没有可核对的从臂实测帧")
    return {
        "source": "log",
        "count": len(values),
        "missing_state": missing,
        "invalid_status": faulty,
        "no_status": unknown,
        "outside_by_joint": outside,
        "j4_limits_deg": [low, high],
        "j4_range_deg": [min(values), max(values)],
        "j4_raw_range": [min(raw), max(raw)] if raw else None,
        "j4_raw_count": len(raw),
        "j4_outside_raw_range": [min(outside_raw), max(outside_raw)] if outside_raw else None,
        "j4_max_excess_deg": max(0.0, low - min(values), max(values) - high),
        "j4_outside_seq": intervals,
    }


def _check_references(rows: list[Row], xyz: bool) -> None:
    """同一个点号只能对应一处独立基准，以便在连接设备之前发现填表问题。"""
    reference = "reference_mm" if xyz else "j4_ref_deg"
    known: Row = {}
    for row in rows:
        name = row["point_id"]
        if known.setdefault(name, row[reference]) != row[reference]:
            raise ValueError(f"{name} 的独立参考值不一致，不同基准请用不同点号")


def _references(path: Path, xyz: bool) -> list[Row]:
    refs: list[Row] = []
    for line, row in tables._rows(path):
        try:
            ref: Row = {k: tables._field(row, k) for k in ("point_id", "reference_method")}
            if xyz:
                ref["reference_mm"] = tables._xyz(row, "reference").tolist()
            else:
                ref["j4_ref_deg"] = tables._number(row, "j4_ref_deg")
                if abs(ref["j4_ref_deg"]) > 180:
                    raise ValueError("参考角必须在 ±180° 内")
            refs.append(ref)
        except ValueError as exc:
            raise ValueError(f"{path.name} 第 {line} 行。{exc}") from exc
    if not refs:
        raise ValueError("独立参考表为空")
    _check_references(refs, xyz)
    return refs


def _measure(row: Row, ref: Row, probe: Row | None) -> Row:
    result = {
        "point_id": ref["point_id"],
        "reference_method": ref["reference_method"],
        "j4_deg": row["state"][3],
        "outside_model": row["outside_model"],
    }
    if probe is None:
        angle = float(numbers(ref.get("j4_ref_deg"), (), "J4 独立参考角"))
        if abs(angle) > 180:
            raise ValueError("参考角必须在 ±180° 内")
        result.update(j4_ref_deg=angle, error_deg=row["state"][3] - angle)
    else:
        reference = numbers(ref.get("reference_mm"), (3,), "独立参考点")
        xyz = np.array(pose.apply_offset(row, probe)["T_base_probe"])[:3, 3] * 1000
        delta = xyz - reference
        result.update(
            reference_mm=reference.tolist(),
            probe_mm=xyz.tolist(),
            delta_mm=delta.tolist(),
            error_mm=float(np.linalg.norm(delta)),
        )
    return result


def _repeatability(results: list[Row], xyz: bool) -> dict[str, Row]:
    """以点号分组，计算反复定位后读数相对本组均值的最大偏离。"""
    _check_references(results, xyz)
    groups: dict[str, list[Row]] = defaultdict(list)
    for result in results:
        groups[result["point_id"]].append(result)
    output = {}
    for name, group in groups.items():
        values = np.array([item["probe_mm" if xyz else "j4_deg"] for item in group]).reshape(len(group), -1)
        radius = np.linalg.norm(values - values.mean(axis=0), axis=1)
        output[name] = {"count": len(group), "max_radius": float(radius.max()) if len(group) > 1 else None}
    return output


def _collect(fk: pose.FollowerFK, path: Path, refs: list[Row], probe: Row | None) -> None:
    if path.exists():
        raise ValueError(f"禁止覆盖已有文件 {path}")
    if probe:
        if probe.get("source") != "follower" or probe.get("model_sha256") != fk.model_sha256:
            raise ValueError("实机只能使用同模型的实测探针")
        opening, tolerance = numbers(
            [probe.get("opening_percent"), probe.get("opening_tolerance")], (2,), "探针开度和容差"
        )
        if not 0 <= opening <= 100 or not 0 <= tolerance < 100:
            raise ValueError("探针开度或容差无效")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pose.read_follower(fk, manual=True) as sample, path.open("x", encoding="utf-8") as out:
        print(f"已卸力，只读从臂。支撑好从臂，保持静止后回车。Ctrl+C 结束。保存到 {path}", file=sys.stderr)
        for index, ref in enumerate(refs, 1):
            target = f"{ref['reference_mm']} mm" if probe else f"J4 {ref['j4_ref_deg']}°"
            while True:
                print(
                    f"[{index}/{len(refs)}] {ref['point_id']} {target} > ",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
                if input().strip():
                    continue
                rows = pose.read_window(sample)
                try:
                    spread = pose.check_still(rows, check_model=probe is not None)
                except pose.UnstableSampleError as exc:
                    print(f"{exc}，重采本点", file=sys.stderr)
                    continue
                row = rows[len(rows) // 2]
                if probe and any(abs(r["state"][5] - opening) > tolerance for r in rows):
                    print("开度与探针标定不匹配，重采本点", file=sys.stderr)
                    continue
                result = _measure(row, ref, probe)
                record = {
                    **row,
                    **ref,
                    "sample_id": index,
                    "planned": len(refs),
                    "spread_deg": spread,
                    "tool_offset_id": probe["tool_offset_id"] if probe else None,
                }
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
                detail = (
                    f"三维误差 {result['error_mm']:.3f} mm"
                    if probe
                    else f"J4 偏差 {result['error_deg']:+.3f}°"
                )
                print(f"{detail}  超出模型 {row['outside_model']}", file=sys.stderr)
                break


def field_report(fk: pose.FollowerFK, path: Path, probe: Row | None) -> Row:
    """只从状态重算，禁止把样例、不同机器或固定点拟合数据当作独立实测。"""
    results: list[Row] = []
    identity: Row = {}
    last_ns = 0
    for i, row in enumerate(pose._rows(path), 1):
        batch = {k: row.get(k) for k in (*pose.IDENTITY, "planned", "tool_offset_id")}
        if identity and identity != batch:
            raise ValueError("不可混用不同来源、机器、工具或标定版本")
        identity = batch
        if (
            row.get("version") != VERSION
            or row.get("base_frame") != BASE
            or row.get("tool_frame") != TOOL
            or row.get("length_unit") != "m"
            or batch["model_sha256"] != fk.model_sha256
            or row.get("sample_id") != i
            or type(batch["planned"]) is not int
            or batch["planned"] < i
            or any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ("point_id", "reference_method")
            )
        ):
            raise ValueError(f"样本 {i} 缺少参考信息或与当前坐标、模型、顺序不符")
        ts = row.get("t_state_ns")
        if batch["source"] == "follower":
            if (
                not batch["arm_id"]
                or not batch["servo_calibration_sha256"]
                or type(ts) is not int
                or ts <= last_ns
            ):
                raise ValueError("实测数据缺少从臂身份、校准指纹或递增时刻")
            last_ns = ts
        elif batch["source"] != "synthetic":
            raise ValueError("只接受从臂实测或明确标注的合成样本")
        if probe and (
            batch["source"] != probe.get("source") or batch["tool_offset_id"] != probe.get("tool_offset_id")
        ):
            raise ValueError("需要采样时使用的同一份探针标定")
        if not probe and batch["tool_offset_id"] is not None:
            raise ValueError("探针样本需要 --probe")
        current = fk.compute(
            row.get("state"),
            t_state_ns=ts,
            source=batch["source"],
            arm_id=batch["arm_id"],
            servo_calibration_sha256=batch["servo_calibration_sha256"],
        )
        results.append(_measure(current, row, probe))
    if not results:
        raise ValueError("没有独立测量样本")
    unit = "mm" if probe else "deg"
    errors = np.asarray([r[f"error_{unit}"] for r in results])
    report = {
        **identity,
        "count": len(results),
        "unit": unit,
        "rows": results,
        "repeatability": _repeatability(results, probe is not None),
        "outside_model_count": sum(bool(r["outside_model"]) for r in results),
        "max_error": float(np.abs(errors).max()),
        "rms_error": float(np.sqrt(np.mean(errors**2))),
    }
    if probe is None:
        ref = np.array([r["j4_ref_deg"] for r in results])
        report["bias_deg"] = float(errors.mean())
        report["slope"] = float(np.polyfit(ref, ref + errors, 1)[0]) if np.ptp(ref) > 1e-6 else None
    return report


def run(args: argparse.Namespace) -> None:
    if args.output and not args.collect:
        raise ValueError("--output 仅供 --collect 使用")
    if args.motion_log:
        if args.probe or args.max_error_deg is not None or args.max_error_mm is not None:
            raise ValueError("历史日志只能核对模型范围，不能指定探针或实测误差阈值")
        report = motion_report(args.motion_log)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"实测 {report['count']} 帧  缺状态向量 {report['missing_state']}  异常状态码 {report['invalid_status']}  无状态码 {report['no_status']}"
            )
            print(
                f"J4 读数 {report['j4_range_deg']}°  模型 {np.round(report['j4_limits_deg'], 4).tolist()}°  最大超出 {report['j4_max_excess_deg']:.4f}°"
            )
            print(
                f"J4 原始刻度 {report['j4_raw_range']}  越界刻度 {report['j4_outside_raw_range']}  各轴越界帧 {report['outside_by_joint']}"
            )
            print(f"J4 越界序号区间（含首尾） {report['j4_outside_seq']}。日志无法验证实际零位和定位精度。")
        return
    probe = read_yaml(args.probe) if args.probe else None
    if probe and (probe.get("kind") != "probe" or not probe.get("tool_offset_id")):
        raise ValueError("--probe 需要 calibrate-tcp --kind probe 生成的偏移")
    if (probe and args.max_error_deg is not None) or (not probe and args.max_error_mm is not None):
        raise ValueError("角度核对用 --max-error-deg，探针核对用 --probe 和 --max-error-mm")
    limit = args.max_error_mm if probe else args.max_error_deg
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("误差上限应为正的有限值")
    fk = pose.FollowerFK()
    path = args.samples
    if args.collect:
        refs = _references(args.collect, probe is not None)
        task = "fk" if probe else "j4"
        path = args.output or DEFAULT_DIR / f"{task}_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
        _collect(fk, path.expanduser(), refs, probe)
    report = field_report(fk, path, probe)
    complete = report["count"] == report["planned"]
    report["within_limit"] = None if limit is None else complete and report["max_error"] <= limit
    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"{report['source']}  采集 {report['count']}/{report['planned']}  最大误差 {report['max_error']:.3f} {report['unit']}  RMS {report['rms_error']:.3f} {report['unit']}"
        )
        for row in report["rows"]:
            delta = (
                f"ΔXYZ {np.round(row['delta_mm'], 3).tolist()} mm"
                if probe
                else f"ΔJ4 {row['error_deg']:+.3f}°"
            )
            print(f"{row['point_id']}  J4 {row['j4_deg']:.3f}°  {delta}  超出模型 {row['outside_model']}")
        if not probe:
            print(f"平均偏差 {report['bias_deg']:+.3f}°  读数对参考角斜率 {report['slope']}（同向应接近 +1）")
        for point, stats in report["repeatability"].items():
            if stats["max_radius"] is not None:
                print(
                    f"{point} 重复 {stats['count']} 次  距均值最大偏差 {stats['max_radius']:.3f} {report['unit']}"
                )
        if report["outside_model_count"]:
            print("存在超出模型的姿态，仅用于角度诊断，不进入手眼标定。")
        if limit is None:
            print("未设阈值，仅报告误差。")
    if not complete:
        raise ValueError("采样未完成，仅报告已采部分")
    if report["within_limit"] is False:
        raise ValueError("最大误差超出指定上限")
