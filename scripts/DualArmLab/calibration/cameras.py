"""Read USB/V4L2 identity without opening or streaming a camera."""

from pathlib import Path

import yaml


def by_id(device: str) -> bool:
    return (
        isinstance(device, str)
        and Path(device).parent == Path("/dev/v4l/by-id")
        and device.endswith("-video-index0")
    )


def configured_ids(config: Path) -> dict[str, str]:
    specs = yaml.safe_load(config.read_text(encoding="utf-8"))["robot"]["cameras"]
    devices = {role: specs[role]["index_or_path"] for role in ("top", "wrist")}
    if not all(by_id(path) for path in devices.values()) or devices["top"] == devices["wrist"]:
        raise ValueError("请在 so101.yaml 中配置两台相机各自的 /dev/v4l/by-id/ 路径")
    return devices


def same_camera(observed: dict, calibrated: dict) -> bool:
    """A verified USB ID can follow the camera to a new socket. Keep legacy port bindings strict."""
    ignored = {"resolved_node"}
    current = observed.get("selected_path", "")
    original = calibrated.get("selected_path") or ""
    if by_id(current) and all(observed.get(k) for k in ("idVendor", "idProduct", "v4l2_name")):
        ignored.add("usb_port")
        # An older calibration may have been recorded by physical port. Preserve the original file.
        if Path(original).parent == Path("/dev/v4l/by-path") and original.endswith("-video-index0"):
            ignored.add("selected_path")
    return {k: v for k, v in observed.items() if k not in ignored} == {
        k: v for k, v in calibrated.items() if k not in ignored
    }


def identity(device: str) -> dict:
    selected = Path(device)
    if not selected.exists():
        raise ValueError("Camera path not present: " + device)
    node = selected.resolve()
    entry = Path("/sys/class/video4linux") / node.name
    if not entry.exists():
        raise ValueError("Not a V4L2 camera node: " + device)
    usb = None
    device_path = (entry / "device").resolve()
    for parent in (device_path, *device_path.parents):
        if (parent / "idVendor").exists():
            usb = parent
            break
    result = {
        "selected_path": device,
        "resolved_node": str(node),
        "v4l2_name": (entry / "name").read_text().strip(),
    }
    if usb:
        result.update(
            {
                key: (usb / key).read_text().strip()
                for key in ["idVendor", "idProduct", "manufacturer", "product", "serial"]
                if (usb / key).exists()
            }
        )
        result["usb_port"] = usb.name
    return result


def inventory() -> list[dict]:
    result = []
    for entry in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            item = identity("/dev/" + entry.name)
        except ValueError:
            continue
        item["stable_paths"] = []
        for folder in ["/dev/v4l/by-id", "/dev/v4l/by-path"]:
            for p in sorted(Path(folder).glob("*")):
                if str(p.resolve()) == item["resolved_node"]:
                    item["stable_paths"].append(str(p))
        result.append(item)
    return result


def require_unambiguous_path(device: str, item: dict) -> None:
    if device.startswith("/dev/video"):
        raise ValueError("Use /dev/v4l/by-path/... or a unique /dev/v4l/by-id/...; video numbers can change")
    if "/by-id/" not in device:
        return
    identical = [
        x
        for x in inventory()
        if (x.get("idVendor"), x.get("idProduct")) == (item.get("idVendor"), item.get("idProduct"))
    ]
    serial_ports = {x.get("usb_port") for x in identical if x.get("serial") == item.get("serial")}
    if len(serial_ports) > 1:
        raise ValueError("有多台同型号相机且序列号无法区分，请先确认主摄和腕摄身份")


def local_camera_paths(path: Path | None = None) -> dict[str, str]:
    """Optional machine-local V4L2 roles. A single role explicitly disables the other."""
    if path is None:
        path = Path.home() / "Work/DualArmLab/data/calibration/camera_ports.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw or not set(raw) <= {"top", "wrist"}:
        raise ValueError(f"{path} 只能包含 top 或 wrist 机位路径")
    for device in raw.values():
        if (
            not isinstance(device, str)
            or Path(device).parent not in (Path("/dev/v4l/by-path"), Path("/dev/v4l/by-id"))
            or not device.endswith("-video-index0")
        ):
            raise ValueError(f"{path} 需要 /dev/v4l/by-id/ 或 /dev/v4l/by-path/ 下的 video-index0 路径")
        if by_id(device) and Path(device).is_char_device():
            require_unambiguous_path(device, identity(device))
    if len(set(raw.values())) != len(raw) or len({Path(d).resolve() for d in raw.values()}) != len(raw):
        raise ValueError("两路指向同一相机，请核对设备路径")
    return dict(raw)
