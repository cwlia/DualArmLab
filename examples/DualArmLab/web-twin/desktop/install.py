#!/usr/bin/python3
"""DualArmLab __VERSION__. Per-user installation, no hardware access."""

import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
HOME = Path.home()
DATA = Path(os.environ.get("XDG_DATA_HOME", HOME / ".local/share"))
DEST = DATA / "DualArmLab" / "v__VERSION__"
WEB = Path("examples/DualArmLab/web-twin")
LOG = DEST / "安装日志.txt"
NAME = "DualArmLab 双臂数字孪生 v__VERSION__"
progress = None


def tool(name: str) -> str:
    """Resolve a desktop utility and report missing dependencies."""
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(f"缺少桌面工具 {name}")
    return str(Path(path).absolute())


def dialog(kind, msg):
    """Show a Zenity message and return the confirmation status."""
    return (
        subprocess.run(
            [tool("zenity"), "--" + kind, "--no-markup", "--width=490", "--title=" + NAME, "--text=" + msg]
        ).returncode
        == 0
    )


def step(msg):
    """Start or update the installation progress window."""
    global progress
    if progress is None:
        progress = subprocess.Popen(
            [
                tool("zenity"),
                "--progress",
                "--pulsate",
                "--no-cancel",
                "--auto-close",
                "--width=480",
                "--title=" + NAME,
                "--text=" + msg,
            ],
            stdin=subprocess.PIPE,
            text=True,
        )
    progress.stdin.write("# " + msg + "\n")
    progress.stdin.flush()


def close_progress():
    """Finish the progress window before opening another dialog."""
    global progress
    if progress:
        progress.stdin.close()
        progress.wait()
        progress = None


def environment(app):
    """Prefer the packaged LeRobot source over system packages."""
    return dict(os.environ, PYTHONPATH=str(app / "src"), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")


def ready(python, app):
    """Probe dependencies and configuration without opening any device."""
    if not python.is_file():
        return False
    probe = """import sys, pathlib
assert sys.version_info >= (3,12)
sys.path.insert(0,'scripts/DualArmLab')
import tkinter, av, cv2, serial, rustypot, devices, record_video, teleop_guard, lerobot
from PIL import ImageTk
assert pathlib.Path(lerobot.__file__).resolve().is_relative_to(pathlib.Path('src').resolve())
av.codec.Codec('libx264','w')
devices.load_config()
"""
    with LOG.open("a") as out:
        return (
            subprocess.run(
                [python, "-c", probe], cwd=app, env=environment(app), stdout=out, stderr=out, timeout=100
            ).returncode
            == 0
        )


def choose_python(app):
    """Reuse a compatible interpreter or ask before installing dependencies."""
    paths = [
        HOME / d / "envs/dualarmlab/bin/python"
        for d in ("miniforge3", "miniconda3", "anaconda3", ".conda", "mambaforge")
    ]
    paths += [HOME / "DualArmLab/.venv/bin/python", DEST / "venv/bin/python", Path("/usr/bin/python3")]
    for python in paths:
        if ready(python, app):
            return python
    close_progress()
    if not dialog(
        "question",
        "未找到可直接使用的采集环境。是否联网下载 Python 3.12 和采集依赖？\n\n将安装到个人目录，不修改已有环境。下载可能需要数 GB。取消后仍可双击 HTML 离线使用。",
    ):
        raise SystemExit
    step("正在下载和安装依赖，请保持网络连接…")
    uv = DEST / "uv"
    shutil.copyfile(BASE / "uv", uv)
    uv.chmod(0o700)
    venv = DEST / "venv"
    with LOG.open("a") as out:
        if not (venv / "bin/python").exists():
            subprocess.run(
                [uv, "venv", "--managed-python", "--python", "3.12", venv],
                cwd=DEST,
                stdout=out,
                stderr=out,
                check=True,
            )
        python = venv / "bin/python"
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                python,
                "--torch-backend",
                "cpu",
                ".[feetech,core_scripts]",
                "PyYAML",
            ],
            cwd=app,
            stdout=out,
            stderr=out,
            check=True,
        )
    if not ready(python, app):
        raise RuntimeError("采集依赖检查未通过，请检查安装日志。")
    return python


def launch():
    """Replace this process with the installed desktop bridge."""
    app = DEST / "app"
    python = Path((DEST / "python.txt").read_text())
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError("采集环境已移动，请重新安装。")
    os.chdir(app)
    # Preserve the launcher PID and forward signals directly to the bridge, without a shell.
    os.execve(str(python), [str(python), str(app / WEB / "bridge/bridge.py")], environment(app))


def install():
    """Validate the extracted package and install it for the current user."""
    if platform.machine() != "x86_64" or not Path("/usr/bin/fuser").exists():
        raise RuntimeError("实机版需要 Ubuntu x86_64 和 psmisc 中的 fuser。")
    step("正在校验安装文件…")
    manifest = json.loads((BASE / "files.json").read_text())
    for item in BASE.rglob("*"):
        if item.is_symlink() or (
            item.is_file()
            and item != BASE / "files.json"
            and str(item.relative_to(BASE.parent)) not in manifest
        ):
            raise RuntimeError(f"发现未验证的安装文件 {item.name}")
    for name, digest in manifest.items():
        file = BASE.parent / name
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"文件校验失败，请完整解压。\n{name}")
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        app = Path(tmp) / "app"
        shutil.copytree(BASE / "app", app)
        shutil.copyfile(BASE.parent / "DualArmLab.html", app / WEB / "DualArmLab.html")
        shutil.copyfile(BASE.parent / "live.py", app / WEB / "live.py")
        step("正在检查 Python、相机编码器和采集程序…")
        python = choose_python(app)
        step("正在创建桌面图标和应用菜单入口…")
        target = DEST / "app"
        if target.exists():
            for cfg in ["so101.yaml", "teleoperate.yaml"]:
                old = target / "configs/DualArmLab" / cfg
                if old.exists():
                    shutil.copyfile(old, app / "configs/DualArmLab" / cfg)
            target.rename(Path(tmp) / "previous")
        try:
            app.rename(target)
        except Exception:
            if (Path(tmp) / "previous").exists():
                (Path(tmp) / "previous").rename(target)
            raise
    shutil.copyfile(__file__, DEST / "run.py")
    (DEST / "python.txt").write_text(str(python))
    # Some xdg-user-dir shell scripts split XDG_CONFIG_HOME at spaces.
    try:
        from gi.repository import GLib
    except ImportError:
        desktop = Path(subprocess.check_output([tool("xdg-user-dir"), "DESKTOP"], text=True).strip())
    else:
        desktop = Path(GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_DESKTOP) or HOME / "Desktop")
    if not desktop.is_absolute():
        desktop = HOME / "Desktop"
    launcher = (
        "[Desktop Entry]\nType=Application\nName="
        + NAME
        + '\nExec=/usr/bin/python3 "'
        + str(DEST / "run.py")
        + '" --launch\nIcon='
        + str(target / WEB / "bridge/bridge.svg")
        + "\nTerminal=false\nCategories=Science;\n"
    )
    for directory in [DATA / "applications", desktop]:
        directory.mkdir(exist_ok=True, parents=True)
        entry = directory / "DualArmLab-Capture-v__VERSION__.desktop"
        entry.write_text(launcher)
        entry.chmod(0o755)
        if directory == desktop and shutil.which("gio"):
            subprocess.run([tool("gio"), "set", entry, "metadata::trusted", "true"], check=False)
    close_progress()
    dialog(
        "info",
        f"安装完成。双击桌面上的「{NAME}」启动。\n\n如桌面要求授权，请右键选择「允许运行」或在应用菜单中搜索 DualArmLab。\n\n请先核对本机端口和校准。安装没有启动任何设备。\n配置目录\n{target}/configs/DualArmLab",
    )


if __name__ == "__main__":
    try:
        DEST.mkdir(parents=True, exist_ok=True)
        if sys.argv[1:] == ["--launch"]:
            launch()
        with (DEST / "install.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            install()
    except Exception as exc:
        close_progress()
        with LOG.open("a") as out:
            traceback.print_exc(file=out)
        dialog("error", f"操作未完成。{exc}\n\n详细信息见 {LOG}")
        sys.exit(1)
