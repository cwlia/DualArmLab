"""主摄投放框与方块只读复核。默认演示，不连接机械臂。"""

import argparse
import hashlib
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
from .pick import box_review, rim_check, scene
from .vision_calibration import Intrinsics, TopCalibration

TITLE = "C01 | Top camera only | S save  B board  Q exit"


def profile(number, thickness):
    """优先沿用该轮已核对的联合板位，普通主摄轮次使用 top_to_board。"""
    top = visual.calibration("top", number)
    root, setup, _, _ = top
    folder = rim_check.current_result(top) if (root / "joint_capture.yaml").exists() else None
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
    return "无双码  ·  使用投放框边缘"


def _lock_digest(info: dict, template: dict) -> str:
    fields = (
        "camera_matrix",
        "distortion_coefficients",
        "T_board_camera_m",
        "table_z_mm",
        "box_rim_height_mm",
    )
    payload = [*[info[k] for k in fields], template]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _restore_lock(cam, frames, height, meta: dict):
    """独立恢复本组现场模板，再用六张原图求当前位移，不复制上次的识别结论。"""
    record = meta.get("rim_lock")
    if not isinstance(record, dict) or not isinstance(record.get("template"), dict):
        raise ValueError("锁框模板缺失，请使用 --no-rim-lock 逐帧复核")
    data = record["template"]
    visual.need(record.get("digest") == _lock_digest(meta, data), "锁框模板或标定参数已变化")
    xy = core.numeric(data["xy_mm"], (4, 2))
    pixels = core.numeric(data["pixels"], (4, 2))
    ref = core.numeric(data["profiles"], (4, 24, 13))
    visual.need(
        np.all((ref >= 0) & (ref <= 255)) and np.min(np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)) > 0,
        "锁框模板无效",
    )
    rim = scene.Rim(pixels, xy, height, blue=data.get("blue") is True)
    lock = box_review.RimLock(cam, None, rim, reference=ref.astype(np.float32))
    burst = box_review.confirm_lock(cam, frames, height, lock)
    return replace(burst, reused=record["reused"]) if burst is not None else None


def review(cam, frames, height, tracker=None, *, use_aruco=False, coordinate_frame="board", locked=None):
    if tracker is not None:
        use_aruco = tracker.use_aruco
    raw = frames[-1]
    info = {
        "allowed_for_motion": False,
        "aruco_enabled": use_aruco,
        "frames": len(frames),
        "frame": coordinate_frame,
        "camera_matrix": cam.intrinsics.matrix.tolist(),
        "distortion_coefficients": cam.intrinsics.distortion.tolist(),
        "box_rim_height_mm": height,
        "table_z_mm": cam.table_d_m * 1000,
        f"T_{coordinate_frame}_camera_m": cam.t_base_camera.tolist(),
    }
    try:
        if tracker is not None:
            row, valid = tracker.update(cam, raw, height)
            info["lock_active"] = tracker.lock is not None
            info["shift_mm"] = tracker.shift_mm
            if not valid:
                info["error"] = "变化待复核，虚线为上次位置。" if row else "正在寻找稳定的投放框和方块…"
                if tracker.moving:
                    info["error"] = "画面正在变化，等待稳定后重新识别。"
                elif row is None and use_aruco:
                    markers = box_review.marker_evidence(cam, cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), height)
                    if markers.warning:
                        info["error"] = markers.warning + "，等待完整框沿。"
                return box_review.overlay(raw, row, False), info
        else:
            if coordinate_frame == "board":
                info["rim_replay"] = "template_v1" if locked is not None else "independent"
            if locked is not None:
                info["lock_active"] = True
                info["rim_lock"] = {
                    "threshold_mm": box_review.LOCK_MM,
                    "reused": locked.reused,
                    "shifts_mm": locked.shifts,
                    "reference_px": locked.lock.rim.pixels.tolist(),
                }
                if coordinate_frame == "board":
                    template = {
                        "xy_mm": locked.lock.rim.xy.tolist(),
                        "pixels": locked.lock.rim.pixels.tolist(),
                        "profiles": locked.lock.reference.tolist(),
                    }
                    if locked.lock.rim.blue:
                        template["blue"] = True
                    info["rim_lock"].update(template=template, digest=_lock_digest(info, template))
            row, spread = box_review.burst(cam, frames, height, use_aruco=use_aruco, locked=locked)
            if locked is not None:
                corners = np.array([r.pixels for r in locked.samples])
                spread = float(np.linalg.norm(corners[:, None] - corners, axis=-1).max())
            info["max_corner_shift_px"] = spread
        count = len(row.inside)
        label = f"框内估计 {count} 块" if count or not row.unknown else "框内数量待复核"
        if row.unknown and count:
            label += "，另有待核区域"
        if row.partial_count:
            label = (f"框内 {count} 块，另有" if count else "框内") + f"疑似 {row.partial_count} 块被遮挡"
        tags = row.markers
        modes = row.frame_modes or (tags.mode,)
        if "aruco_estimate" in modes and not count:
            label = "框内数量待复核"
        if not row.inside_stable:
            label = "框内变化待复核"
        info.update(
            inside_stable=row.inside_stable,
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
            packed_sizes=list(row.packed_sizes) if row.outside_stable else [],
            near_rim_px=[point.tolist() for point in row.near_rim] if row.outside_stable else [],
            inside_label=label,
            partial_inside=row.partial_count,
            estimated_inside=count
            if row.inside_stable and not row.unknown and (count or "aruco_estimate" not in modes)
            else None,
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


def replay(
    source,
    number=None,
    *,
    use_aruco=False,
    output=None,
    strict=False,
    suggest_separation=False,
    enable_lock=True,
):
    """只读历史原图，复算结果写到单独目录。"""
    groups = sorted(p for p in source.glob("P[0-9]*") if p.is_dir())
    if not groups:
        raise ValueError("没有找到包含六帧原图的 P 组目录")
    target = (output or source) / ("稳定性复算-" + core.stamp())
    target.mkdir(parents=True)
    legacy = None
    previous_lock = None
    last_setup = None
    tracker = box_review.Tracker(use_aruco=use_aruco, enable_lock=enable_lock)
    processed = passed = rim_ok = grasp_ok = place_ok = 0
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
        # 不跨相机、内参、板位或高度沿用模板。即便标定相同，也逐帧核对实拍框沿。
        setup_key = (
            optical.matrix.tobytes(),
            optical.distortion.tobytes(),
            cam.t_base_camera.tobytes(),
            cam.table_d_m,
            height,
        )
        if setup_key != last_setup:
            previous_lock = None
            tracker.reset()
            last_setup = setup_key
        elif previous_lock is not None:
            cam = previous_lock.camera
        locked = None
        if tracker.enable_lock:
            mode = meta.get("rim_replay")
            if mode == "template_v1":
                locked = _restore_lock(cam, frames, height, meta)
            elif mode is None:
                # 旧记录没有预览模板，只能按历史顺序重新建锁。
                locked = box_review.confirm_lock(cam, frames, height, previous_lock)
                if locked is None and previous_lock is not None:
                    locked = box_review.confirm_lock(cam, frames, height)
            elif mode != "independent":
                raise ValueError("不支持的锁框记录版本")
            previous_lock = locked.lock if locked and mode is None else None
        view, info = review(cam, frames, height, use_aruco=use_aruco, locked=locked)
        if tracker.enable_lock:
            info["replay_source"] = meta.get("rim_replay", "legacy_reconstructed")
            if meta.get("rim_replay") == "template_v1" and locked is None:
                info["replay_source"] = "template_rejected_independent"
        fits_before = tracker.fit_calls
        preview = [review(cam, [f], height, tracker)[1] for f in frames]
        info["preview_rim_fits"] = tracker.fit_calls - fits_before
        info["preview_locked"] = [p.get("lock_active", False) for p in preview]
        info["preview_counts"] = [p.get("estimated_inside") for p in preview]
        info["preview_outside"] = [p.get("outside") for p in preview]
        msg = info.get("error") or f"{group.name}  角点最大变化 {info['max_corner_shift_px']:.2f} px"
        if strict:
            view = checked_view(view, info, cam, frames, height, locked=locked)
            passed += int(info["selection"]["passed"])
            rim_ok += int(info["selection"]["rim_stable"])
            grasp_ok += int(info["selection"]["grasp"]["passed"])
            place_ok += int(info["selection"]["place"]["passed"])
            msg = f"{group.name} · " + info["selection"]["message"]
            if suggest_separation:
                msg = f"{group.name} · " + separation_advice(info) + " · " + info["selection"]["message"]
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
    if strict:
        print(
            f"稳定投放框 {rim_ok}/{processed}，抓取单块候选 {grasp_ok}/{processed}，投放区可选位 {place_ok}/{processed}。"
        )
        print(f"只读全场复核通过 {passed}/{processed} 组，未连接设备。")
    return target


def panel(view, info, message, *, mode="live"):
    canvas = Image.new("RGB", (1000, 480), "#111c2a")
    canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
    draw = ImageDraw.Draw(canvas)

    if _cjk_font(16, False) is None:
        heading = {
            "live": "Live camera",
            "demo": "Synthetic demo",
            "replay": "Offline replay",
            "diagnostic": "Review only - STOP",
        }[mode]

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
            "Q  Exit" if mode in ("live", "demo") else "",
        ]
        if "selection" in info:
            check = info["selection"]
            lines[2:6] = [
                f"Rim   {check['rim_hits']}/{FRAMES}   stable: {check['rim_stable']}",
                f"Single grasp target   {check['grasp']['passed']}",
                f"Drop zone   {check['place']['passed']}",
                f"Full scene   {check['passed']}",
            ]
        for i, text in enumerate(lines):
            draw.text((660, 20 + 54 * i), text, font=ImageFont.load_default(size=17), fill="white")
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    def line(y, text, size=16, color="#c1d0df"):
        face = _cjk_font(size, size >= 20) or _cjk_font(size, False)
        for j, part in enumerate(_lines(text, face, 324)[:3]):
            draw.text((660, y + j * (size + 6)), part, font=face, fill=color)

    line(18, "主摄投放框复核", 23, "white")
    line(59, "仅视觉检测   ·   不控制机械臂")
    line(
        96,
        (
            f"已锁框 · 最大位移 {max(info['rim_lock']['shifts_mm']):.2f} mm"
            if "rim_lock" in info
            else f"已锁框 · 位移 {info['shift_mm']:.2f} / {box_review.LOCK_MM:g} mm"
            if info.get("lock_active")
            else "六帧复核"
            if info["frames"] == FRAMES
            else "实时估计  ·  框内外分别确认"
        ),
        16,
        "#7bc5ff",
    )
    check = info.get("selection")
    if check:
        line(
            127,
            f"投放框 {check['rim_hits']}/{FRAMES} 帧 · " + ("稳定" if check["rim_stable"] else "待复核"),
            18,
            "#7bc5ff",
        )
        for y, label, key in [(169, "抓取候选", "grasp"), (209, "投放区", "place")]:
            stage = check[key]
            line(
                y,
                label + "  " + stage.get("message", "待复核").split("，")[0][:14],
                15,
                "#67edb5" if stage["passed"] else "#ffba65",
            )
        if check["passed"]:
            message = f"计数复核通过 · 框外 {check['outside']} 块，框内 {check['inside']} 块。仍需检查张爪间距和路径。"
        else:
            message = "全场待复核 · " + check["message"].split(" · ")[-1]
    elif "error" in info:
        line(131, info["error"], 17, "#ffba65")
    else:
        line(
            129,
            (
                f"框外估计 {info['outside']} 块"
                + (f"  ·  贴靠 {info['outside_pairs']} 对" if info.get("outside_pairs") else "")
                + ("  ·  成团仅计数" if info.get("packed_sizes") else "")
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
            "#ffba65" if info["unresolved"] or not info.get("inside_stable", True) else "#67edb5",
        )
        line(
            202,
            info["marker_status"],
            15,
            "#ffba65" if "aruco_estimate" in info["frame_modes"] else "#8fcaee",
        )
    if not check and info.get("near_rim_px"):
        line(227, f"紫圈 · {len(info['near_rim_px'])} 块贴近盒沿，仅计数", 15, "#f499eb")
    line(254, message, 16, "#ffcf87")
    if mode == "live":
        line(326, "S   读取并保存新一组六帧")
        line(362, "B   用五圆板临时更新板位")
        line(398, "R   重新找框       Q   退出")
    elif mode == "demo":
        line(326, "示例包含两个相贴的框内方块")
        line(362, "运行时加 --live 打开已标定主摄")
        line(398, "Q   退出演示")
    elif mode == "diagnostic":
        line(346, "未生成可执行路线", 18, "#ffba65")
        line(387, "图中数量和标记仅供人工复核")
    else:
        line(326, "历史画面复算  ·  未连接设备")
        if "separation" in info:
            line(364, info["separation"]["message"], 16, "#7bc5ff")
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


def check_selection(cam, frames, height, *, locked=None):
    """同一组六帧分别评估单块、投放区与原有全场检查。三项都不授权运动。"""
    grasp = {"passed": False}
    place = {"passed": False}
    result = {
        "passed": False,
        "allowed_for_motion": False,
        "grasp": grasp,
        "place": place,
        "rim_hits": 0,
        "rim_stable": False,
    }
    try:
        visual.need(len(frames) == FRAMES, f"选块需要 {FRAMES} 帧主摄原图")
        if locked is None:
            groups, samples = scene.scan_frames(cam, frames, height, "place")
            result["rim_method"] = "independent"
        else:
            # 只读诊断用每帧实测的边缘位移评估占用，不将锁定模板写入运动链。
            groups = [scene.candidates(cam, frame) for frame in frames]
            samples = locked.samples
            result["rim_method"] = "blue_refit" if locked.lock.rim.blue else "edge_tracking"
        rims = [r for r in samples if r is not None]
        result["rim_hits"] = len(rims)
        result["rim_by_frame"] = [r is not None for r in samples]
        try:
            pts = scene.grasp_candidates(cam, frames, groups, rims)
            grasp.update(
                passed=bool(pts),
                pixels=pts,
                message=f"独立单块 {len(pts)} 个" if pts else "无连续六帧的独立框外单块",
            )
        except (ValueError, cv2.error) as exc:
            grasp["message"] = str(exc)
        try:
            visual.need(len(rims) == FRAMES, f"投放框仅 {len(rims)}/{FRAMES} 帧")
            for rim in rims[1:]:
                rims[0].check(rim)
            result["rim_stable"] = True
            result["rim_px"] = rims[-1].pixels.tolist()
            tray = scene.placement_scene(cam, frames, groups, rims)
            slots = tray.rim.slots(tray.inside, multiple=True)
            place.update(
                passed=bool(slots),
                inside=len(tray.inside),
                slots=len(slots),
                message=f"可选落点 {len(slots)} 个" if slots else "没有可用投放位置",
            )
        except (ValueError, cv2.error) as exc:
            place["message"] = str(exc)
        # 兼容原六帧全场检查。不能以任一单项代替全场检查、张爪间距或运动规划。
        observed = scene.assemble(camera=cam, frames=frames, groups=groups, rims=rims, until="place")
        visual.need(observed.rim is not None, "未定位到完整投放框")
        observed.require_resolved()
        visual.need(bool(observed.outside), "没有可确认的框外方块")
        result.update(
            passed=True,
            outside=len(observed.outside),
            inside=len(observed.inside),
            inside_px=[c.pixel.tolist() for c in observed.inside],
            outside_px=[c.pixel.tolist() for c in observed.outside],
        )
        result["message"] = f"框外 {len(observed.outside)} 块，框内 {len(observed.inside)} 块"
    except (ValueError, cv2.error) as exc:
        result["message"] = str(exc)
    result["message"] = (
        ("锁框复核 · " if locked else "")
        + f"投放框 {result['rim_hits']}/{FRAMES} · 抓取单块{'有' if grasp['passed'] else '待核'} · 投放区{'有位' if place['passed'] else '待核'}"
        + (" · 全场通过" if result["passed"] else " · 全场未过")
        + " · "
        + result["message"]
    )
    return result


def checked_view(view, info, cam, frames, height, *, locked=None):
    """保留预览记录。预览丢失时，六帧复核的当帧框沿及目标仍可独立显示。"""
    check = check_selection(cam, frames, height, locked=locked)
    info["selection"] = check
    mismatch = check["passed"] and (
        check["outside"] != info.get("outside") or check["inside"] != info.get("estimated_inside")
    )
    if ("error" not in info and not mismatch) or not check["rim_stable"]:
        return view
    info["overlay_source"] = "six_frame_review"
    view = frames[-1].copy()
    cv2.polylines(view, [np.rint(check["rim_px"]).astype(np.int32)], True, (245, 195, 20), 2, cv2.LINE_AA)
    for points, color in [
        (check.get("inside_px", []), (0, 210, 255)),
        (check.get("outside_px", check["grasp"].get("pixels", [])), (105, 240, 85)),
    ]:
        for point in points:
            cv2.circle(view, tuple(np.rint(point).astype(int)), 12, color, 2, cv2.LINE_AA)
    return view


def separation_advice(info):
    """只给复核建议。估计数量不替代六帧检查或机械臂路径验证。"""
    check = info["selection"]
    count = info.get("outside")
    grouped = sum(info.get("packed_sizes", [])) + 2 * (info.get("outside_pairs") or 0)
    if check["passed"] and not check.get("grasp", {}).get("passed", True):
        msg = "计数已确认，未见独立单块，不拨动"
    elif info.get("error") or count is None:
        msg = "画面不稳，先重拍"
    elif info.get("near_rim_px") or any(info.get("cutoff_edges", ())):
        msg = "贴框或遮挡，不拨动"
    elif grouped and not check["passed"]:
        msg = "疑似贴靠，先复核，不拨动"
    elif (
        not check["passed"]
        or count != check.get("outside")
        or info.get("estimated_inside") != check.get("inside")
    ):
        msg = "先复核场景，不拨动"
    elif not grouped:
        msg = "未见稳定贴靠"
    elif count > grouped:
        msg = "优先评估独立方块"
    else:
        msg = "建议评估分离，再拍六帧"
    info["separation"] = {
        "message": msg,
        "estimated_grouped": grouped,
        "allowed_for_motion": False,
    }
    return msg


def live(
    cam,
    setup,
    intr,
    height,
    base,
    *,
    use_aruco=False,
    strict=False,
    suggest_separation=False,
    enable_lock=True,
):
    print("已启用投放框双码对照。" if use_aruco else "仅按框沿定位，未启用 ArUco。黄边表示疑似遮挡。")
    if enable_lock and not use_aruco:
        print(
            f"两帧确认后锁框，角点相对初始位置偏移超过 {box_review.LOCK_MM:g} mm 或边缘失效时重找。R 手动重找。"
        )
    print("S 保存，B 临时重读板位，Q 退出。保存目录", base, flush=True)
    msg = "按 S 保存并检查六帧。支架动过先按 B 重读板位。" if strict else "主摄支架若动过，先按 B 重读板位。"
    index = 0
    tracker = box_review.Tracker(use_aruco=use_aruco, enable_lock=enable_lock)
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
                if key in (82, 114):
                    tracker.reset()
                    msg = "已解除锁框，正在重新确认框沿。"
                    continue
                if key in (66, 98):
                    try:
                        cam = board_pose(read, intr, cam)
                        tracker = box_review.Tracker(use_aruco=use_aruco, enable_lock=enable_lock)
                        msg = "板位更新成功，仅本次有效。移走板再摆投放框。"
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
                    locked = None
                    if tracker.enable_lock:
                        locked = box_review.confirm_lock(cam, frames, height, tracker.lock)
                        if locked is None and tracker.lock is not None:
                            locked = box_review.confirm_lock(cam, frames, height)
                    view, info = review(cam, frames, height, use_aruco=use_aruco, locked=locked)
                    tracker.reset()
                    if locked is not None:
                        tracker.lock = locked.lock
                    msg = f"{dest.name} 已存。" + info.get("error", info.get("marker_status", ""))
                    if strict:
                        view = checked_view(view, info, cam, frames, height, locked=locked)
                        msg = f"上次保存 {dest.name} · " + info["selection"]["message"]
                        if suggest_separation:
                            msg = (
                                f"上次 {dest.name} · "
                                + info["selection"]["message"]
                                + " · "
                                + separation_advice(info)
                            )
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
    parser.add_argument("--no-rim-lock", action="store_true", help="关闭只读锁框，按原逐帧流程作对照")
    parser.add_argument("--aruco", action="store_true", help="实时或回放时启用可选投放框双码 21、22")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="实时保存或回放时做六帧只读复核，配合 --no-rim-lock 使用原正式检查",
    )
    parser.add_argument(
        "--suggest-separation",
        action="store_true",
        help="保存或回放六帧时提示框外贴靠及分离建议，自动启用 --strict，不控制机械臂",
    )
    args = parser.parse_args(argv)
    args.strict = args.strict or args.suggest_separation
    if args.strict and not (args.live or args.replay):
        parser.error("--strict 需搭配 --live 或 --replay")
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
        replay(
            args.replay,
            args.round,
            use_aruco=args.aruco,
            output=args.output,
            strict=args.strict,
            suggest_separation=args.suggest_separation,
            enable_lock=not args.no_rim_lock,
        )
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
        live(
            cam,
            setup,
            intr,
            height,
            base,
            use_aruco=args.aruco,
            strict=args.strict,
            suggest_separation=args.suggest_separation,
            enable_lock=not args.no_rim_lock,
        )
    else:
        demo(args.check, args.snapshot)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, cv2.error) as exc:
        sys.exit(f"未完成。{exc}")
