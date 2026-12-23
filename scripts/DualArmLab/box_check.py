"""主摄白框与方块只读复核。默认演示，不连接机械臂。"""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .calibration import capture, core, visual
from .calibration.preview_text import _cjk_font, _lines
from .hover_vision import FRAMES, SIDE_MM
from .pick import box_review, rim_check
from .vision_calibration import Intrinsics, TopCalibration

TITLE = "C01 | Top camera only | S save  B board  Q exit"


def profile(number, thickness):
    """优先沿用该轮已核对的联合板位，普通主摄轮次使用 top_to_board。"""
    root, setup, _, sha = visual.calibration("top", number)
    pointer = root / "joint_capture.yaml"
    folder = None
    if pointer.exists():
        data = core.read_yaml(pointer)
        visual.need(
            data["status"] == "ready" and data["batch"] == setup["setup_id"] and data["top_sha256"] == sha,
            "本轮联合采集未完成或主摄参数已变",
        )
        wrist = visual.calibration("wrist", data["wrist_round"])
        visual.need(wrist[3] == data["wrist_sha256"], "腕摄内参已变")
        parent = wrist[0] / "手眼标定"
        folder = (parent / data["session"] / data["result"]).resolve()
        visual.need(
            folder.parent.parent == parent.resolve()
            and core.digest(folder / "top_to_base.candidate.yaml") == data["sha256"],
            "联合结果路径或摘要已改变",
        )
    cam, setup, intr = rim_check.board_camera(setup["round_number"], folder)
    visual.need(setup["image_size"] == [640, 480], "需要 640×480 主摄标定轮次")
    return root, replace(cam, table_d_m=-thickness / 1000), setup, intr


def board_pose(read, intr, cam):
    hits = []
    for i in range(12):
        frame = read()
        try:
            hits.append((i, frame, visual.detect(frame, intr)))
        except ValueError:
            continue
    (_, _, points), _ = visual.choose(hits)
    pose = visual.solve(points, intr)
    visual.need(pose["rms_px"] <= 1, "板位拟合超过 1 px，请检查板面")
    matrix = np.asarray(pose["T_board_from_camera"], dtype=float).copy()
    matrix[:3, 3] *= 0.001
    return replace(cam, t_base_camera=matrix)


def marker_label(evidence: box_review.MarkerEvidence, modes: tuple[str, ...]) -> str:
    if len(set(modes)) > 1:
        return f"双码与四边同时通过 {modes.count('aruco_edges')}/{len(modes)} 帧，待复核"
    if evidence.mode == "aruco_edges":
        return "ArUco 21 + 22  ·  四边已复核"
    if evidence.mode == "aruco_estimate":
        return "双码估算  ·  黄虚线，四边未确认"
    if evidence.warning:
        return "回退到边缘  ·  " + evidence.warning
    return "无双码  ·  使用白框边缘"


def review(cam, frames, height, tracker=None, *, use_aruco=False):
    if tracker is not None:
        use_aruco = tracker.use_aruco
    raw = frames[-1]
    info = {
        "allowed_for_motion": False,
        "aruco_enabled": use_aruco,
        "frames": len(frames),
        "frame": "board",
        "camera_matrix": cam.intrinsics.matrix.tolist(),
        "distortion_coefficients": cam.intrinsics.distortion.tolist(),
        "box_rim_height_mm": height,
        "table_z_mm": cam.table_d_m * 1000,
        "T_board_camera_m": cam.t_base_camera.tolist(),
    }
    try:
        if tracker is not None:
            row, valid = tracker.update(cam, raw, height)
            if not valid:
                info["error"] = "变化待复核，虚线为上次位置。" if row else "正在寻找稳定的白框和方块…"
                if tracker.moving:
                    info["error"] = "画面正在变化，等待稳定后重新识别。"
                elif row is None and use_aruco:
                    markers = box_review.marker_evidence(cam, cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), height)
                    if markers.warning:
                        info["error"] = markers.warning + "，等待完整框沿。"
                return box_review.overlay(raw, row, False), info
        else:
            row, spread = box_review.burst(cam, frames, height, use_aruco=use_aruco)
            info["max_corner_shift_px"] = spread
        count = len(row.inside)
        label = f"框内估计 {count} 块" if count or not row.unknown else "框内数量待复核"
        if row.unknown and count:
            label += "，另有遮挡"
        if row.partial_count:
            label = (f"框内 {count} 块，另有" if count else "框内") + f"疑似 {row.partial_count} 块被遮挡"
        tags = row.markers
        modes = row.frame_modes or (tags.mode,)
        if "aruco_estimate" in modes and not count:
            label = "框内数量待复核"
        info.update(
            marker_ids=[key for key, _ in tags.quads],
            marker_status=marker_label(tags, modes)
            if use_aruco
            else ("框沿定位  ·  黄边为疑似遮挡" if any(row.cutoff) else "框沿定位  ·  未使用方向码"),
            marker_gap_mm=tags.gap_mm,
            frame_modes=list(modes),
            all_tags_and_edges=all(mode == "aruco_edges" for mode in modes),
            predicted_rim_px=None if tags.predicted is None else tags.predicted.pixels.tolist(),
            outside=len(row.outside) if row.outside_stable else None,
            outside_pairs=row.outside_pairs if row.outside_stable else None,
            near_rim_px=[point.tolist() for point in row.near_rim] if row.outside_stable else [],
            inside_label=label,
            partial_inside=row.partial_count,
            estimated_inside=count if not row.unknown and (count or "aruco_estimate" not in modes) else None,
            estimated_px=row.inside.tolist(),
            confirmed_inside=0,
            inside_px=[],
            unresolved=[{"box_px": box} for box in row.unknown],
            cutoff_edges=list(row.cutoff),
            rim_px=row.rim.pixels.tolist(),
            outside_px=row.outside.tolist() if row.outside_stable else [],
        )
        return box_review.overlay(raw, row, True), info
    except (ValueError, cv2.error) as exc:
        info["error"] = str(exc) + " 请移开手、露出四边，待画面稳定后再保存。"
        return raw.copy(), info


def replay(source, number=None, *, use_aruco=False, output=None):
    """只读历史原图，复算结果写到单独目录。"""
    groups = sorted(p for p in source.glob("P[0-9]*") if p.is_dir())
    if not groups:
        raise ValueError("没有找到包含六帧原图的 P 组目录")
    target = (output or source) / ("稳定性复算-" + core.stamp())
    target.mkdir(parents=True)
    legacy = None
    processed = 0
    print("复算目录", target)
    for group in groups:
        paths = sorted(group.glob("top_*.png"))
        if len(paths) != FRAMES:
            print(group.name, "原图不完整，跳过")
            continue
        meta = json.loads((group / "result.json").read_text())
        if "camera_matrix" not in meta:
            visual.need(number is not None, "旧记录不含内参，请用 --round 指定原主摄轮次")
            if legacy is None:
                _, setup, intr, _ = visual.calibration("top", number)
                visual.need(setup["image_size"] == [640, 480], "旧记录需要 640×480 标定")
                legacy = dict(intr, box_rim_height_mm=setup["box_rim_height_mm"])
            meta.update(
                {
                    key: legacy[key]
                    for key in ("camera_matrix", "distortion_coefficients", "box_rim_height_mm")
                }
            )
        optical = Intrinsics(
            "replay",
            "top",
            "real",
            core.numeric(meta["camera_matrix"], (3, 3)),
            np.asarray(meta["distortion_coefficients"], dtype=float),
        )
        height = float(meta["box_rim_height_mm"])
        cam = TopCalibration(
            optical,
            core.numeric(meta["T_board_camera_m"], (4, 4)),
            np.array([0.0, 0.0, 1.0]),
            meta["table_z_mm"] * 0.001,
            None,
        )
        frames = [cv2.imread(str(path)) for path in paths]
        if any(im is None or im.shape != (480, 640, 3) for im in frames):
            raise ValueError(f"{group.name} 主摄原图不可读或尺寸异常。")
        view, info = review(cam, frames, height, use_aruco=use_aruco)
        tracker = box_review.Tracker(use_aruco=use_aruco)
        preview = [review(cam, [f], height, tracker)[1] for f in frames]
        info["preview_counts"] = [p.get("estimated_inside") for p in preview]
        info["preview_outside"] = [p.get("outside") for p in preview]
        msg = info.get("error") or f"{group.name}  角点最大变化 {info['max_corner_shift_px']:.2f} px"
        print(
            msg,
            info.get("inside_label", ""),
            "框外",
            info.get("outside"),
            "预览",
            info["preview_counts"],
        )
        capture.save_png(target / (group.name + ".png"), panel(view, info, msg, mode="replay"))
        processed += 1
        (target / (group.name + ".json")).write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")

    visual.need(processed > 0, "没有完整的六帧记录")
    return target


def panel(view, info, message, *, mode="live"):
    canvas = Image.new("RGB", (1000, 480), "#111c2a")
    canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
    draw = ImageDraw.Draw(canvas)

    if _cjk_font(16, False) is None:
        heading = {"live": "Live camera", "demo": "Synthetic demo", "replay": "Offline replay"}[mode]

        def count(key):
            return info[key] if info.get(key) is not None else "unconfirmed"

        lines = [
            f"Box review  /  {heading}",
            "Vision only  |  No arm control",
            f"Outside   {count('outside')}",
            f"Inside    {count('estimated_inside')}",
            f"Near rim  {len(info.get('near_rim_px', []))}  (count only)",
            "Check visibility and stability" if "error" in info else "Yellow: estimate   Green: outside",
            "S  Save six frames    B  Board pose" if mode == "live" else "",
            "Q  Exit" if mode != "replay" else "",
        ]
        for i, text in enumerate(lines):
            draw.text((660, 20 + 54 * i), text, font=ImageFont.load_default(size=17), fill="white")
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    def line(y, text, size=16, color="#c1d0df"):
        face = _cjk_font(size, size >= 20) or _cjk_font(size, False)
        for j, part in enumerate(_lines(text, face, 324)[:3]):
            draw.text((660, y + j * (size + 6)), part, font=face, fill=color)

    line(18, "主摄白框复核", 23, "white")
    line(59, "仅视觉检测   ·   不控制机械臂")
    line(
        96,
        "六帧复核" if info["frames"] == FRAMES else "连续跟踪  ·  双帧确认",
        16,
        "#7bc5ff",
    )
    if "error" in info:
        line(131, info["error"], 17, "#ffba65")
    else:
        line(
            129,
            (
                f"框外估计 {info['outside']} 块"
                + (f"  ·  贴靠 {info['outside_pairs']} 对" if info.get("outside_pairs") else "")
            )
            if info["outside"] is not None
            else "框外待复核",
            19,
            "white",
        )
        line(
            168,
            info["inside_label"],
            18,
            "#ffba65" if info["unresolved"] else "#67edb5",
        )
        line(
            202,
            info["marker_status"],
            15,
            "#ffba65" if "aruco_estimate" in info["frame_modes"] else "#8fcaee",
        )
    if info.get("near_rim_px"):
        line(227, f"紫圈 · {len(info['near_rim_px'])} 块贴近盒沿，仅计数", 15, "#f499eb")
    line(254, message, 16, "#ffcf87")
    if mode == "live":
        line(326, "S   读取并保存新一组六帧")
        line(362, "B   用五圆板临时更新板位")
        line(398, "Q   退出并释放主摄")
    elif mode == "demo":
        line(326, "示例包含两个相贴的框内方块")
        line(362, "运行时加 --live 打开已标定主摄")
        line(398, "Q   退出演示")
    else:
        line(326, "历史画面复算  ·  未连接设备")
    line(444, "黄圈为估计，绿圈为框外，橙框待核对", 15, "#ffba65")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def sample():
    """仅生成投影轮廓，不加载运动学、串口或个人实测参数。"""
    k = Intrinsics(
        "demo", "top", "synthetic", np.array([[560.0, 0, 320], [0, 560, 240], [0, 0, 1]]), np.zeros(5)
    )
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.45
    cam = TopCalibration(k, pose, np.array([0.0, 0.0, 1.0]), 0.0, None)
    frame = np.full((480, 640, 3), 170, np.uint8)
    square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])

    def pixels(points, z):
        return np.rint(rim_check.project(cam, points, z)).astype(np.int32)

    cv2.polylines(frame, [pixels(square * [52, 39], 42)], True, (234, 234, 234), 3)
    for center in [(-10, 0), (10, 12), (68, 0), (110, 60)]:
        xy = square * SIDE_MM / 2 + center
        hull = cv2.convexHull(np.vstack([pixels(xy, 0), pixels(xy, SIDE_MM)]))
        cv2.fillConvexPoly(frame, hull, (21, 21, 21))
    return cam, frame


def demo(check, snapshot):
    cam, frame = sample()
    view, info = review(cam, [frame] * FRAMES, 42.0)
    visual.need(info.get("estimated_inside") == 2 and info.get("outside") == 2, f"合成场景未通过 {info}")
    image = panel(view, info, "合成演示 · 未连接设备", mode="demo")
    print("离线检测通过。合成画面框内 2 块，框外 2 块。未连接设备。")
    if snapshot:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        capture.save_png(snapshot, image)
    if check:
        return
    title = "C01 | Demo | Q exit"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(title, 1000, 480)
        cv2.imshow(title, image)
        while cv2.waitKey(50) & 255 not in (27, 81, 113):
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


def live(cam, setup, intr, height, base, *, use_aruco=False):
    print("已启用白框双码对照。" if use_aruco else "仅按框沿定位，未启用 ArUco。黄边表示疑似遮挡。")
    print("S 保存，B 临时重读板位，Q 退出。保存目录", base, flush=True)
    msg = "主摄支架若动过，先按 B 重读板位。"
    index = 0
    tracker = box_review.Tracker(use_aruco=use_aruco)
    with visual.stream(setup, intr) as (read, _):
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        try:
            cv2.resizeWindow(TITLE, 1100, 528)
            while True:
                view, info = review(cam, [read()], height, tracker)
                cv2.imshow(TITLE, panel(view, info, msg))
                key = cv2.waitKey(10) & 255
                if key in (27, 81, 113) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (66, 98):
                    try:
                        cam = board_pose(read, intr, cam)
                        tracker = box_review.Tracker(use_aruco=use_aruco)
                        msg = "板位更新成功，仅本次有效。移走板再摆白框。"
                    except (ValueError, cv2.error) as exc:
                        msg = "未更新，请重试。" + str(exc)
                    print(msg, flush=True)
                if key in (83, 115):
                    frames = [read() for _ in range(FRAMES)]
                    index += 1
                    dest = base / f"P{index:02d}"
                    dest.mkdir(parents=True, exist_ok=False)
                    for i, frame in enumerate(frames, 1):
                        capture.save_png(dest / f"top_{i:02d}.png", frame)
                    print(f"{dest.name} 六张原图已保存", dest, flush=True)
                    view, info = review(cam, frames, height, use_aruco=use_aruco)
                    tracker = box_review.Tracker(use_aruco=use_aruco)
                    msg = f"{dest.name} 已存。" + info.get("error", info.get("marker_status", ""))
                    capture.save_png(dest / "review.png", panel(view, info, msg))
                    (dest / "result.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
                    print(msg, dest, flush=True)
        finally:
            cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="只打开已标定的主摄")
    modes.add_argument("--replay", type=Path, help="离线复算含 P01 等分组的复核目录")
    parser.add_argument("--round", type=int, help="主摄轮次，实时默认使用当前轮，旧记录须指定原轮次")
    parser.add_argument("--check", action="store_true", help="离线自检，搭配 --live 时仅检查标定文件")
    parser.add_argument("--snapshot", type=Path, help="保存合成演示截图 PNG")
    parser.add_argument("--output", type=Path, help="采集或复算的输出父目录")
    parser.add_argument("--board-mm", type=float, default=4.0, help="标定板厚度，默认 4 mm")
    parser.add_argument("--aruco", action="store_true", help="实时或回放时启用可选白框双码 21、22")
    args = parser.parse_args(argv)
    if args.check and args.replay:
        parser.error("--replay 已是离线模式，请去掉 --check")
    if args.snapshot and (args.live or args.replay):
        parser.error("--snapshot 仅用于合成演示")
    if not args.live and not args.replay and (args.round is not None or args.aruco or args.output):
        parser.error("请选择 --live 或 --replay")
    if args.live:
        visual.need(np.isfinite(args.board_mm) and args.board_mm >= 0, "板厚无效")
        root, cam, setup, intr = profile(args.round, args.board_mm)
        height = float(setup["box_rim_height_mm"])
        print(f"主摄第 {setup['round_number']} 轮 640×480，板厚 {args.board_mm:g} mm，框沿 {height:g} mm。")
        if args.check:
            print("标定文件检查通过，未打开设备。")
            return
    if args.replay:
        replay(args.replay, args.round, use_aruco=args.aruco, output=args.output)
        return
    if not args.check:
        if sys.platform.startswith("linux"):
            visual.need(
                os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"),
                "请在桌面终端运行，或用 --check 离线自检",
            )
        visual.need(
            not any(
                line.strip().startswith("GUI:") and "NONE" in line
                for line in cv2.getBuildInformation().splitlines()
            ),
            "此环境为无窗口版 OpenCV，请使用独立 GUI 环境",
        )
    if args.live:
        base = (args.output or root / "reports") / ("框内复核-" + core.stamp())
        live(cam, setup, intr, height, base, use_aruco=args.aruco)
    else:
        demo(args.check, args.snapshot)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, cv2.error) as exc:
        sys.exit(f"未完成。{exc}")
