"""Package the committed desktop viewer and capture sources for Ubuntu x86_64."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WEB = "examples/DualArmLab/web-twin"
UV_VERSION = "0.13.14"
UV_SHA256 = "aa35db9db8270dfef02f15dd2d48fe54cfae0330e0ce96c1b20176fb8fcf5ad0"
APP_PATHS = (
    "src/lerobot",
    "scripts/DualArmLab",
    "configs/DualArmLab",
    "setup.py",
    "pyproject.toml",
    "README.md",
    "LICENSE",
)
BRIDGE = ("bridge.py", "bridge.svg", "panel.html", "recordings.py", "review.html", "review.js", "terminal.py")


def snapshot() -> tuple[str, dict[str, bytes]]:
    """Read only the release inputs committed at the same Git revision."""
    git = ["git", "-C", str(ROOT)]
    sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([*git, "diff", "--exit-code", "--stat", sha, "--", *APP_PATHS, WEB], check=True)
    data = subprocess.check_output([*git, "archive", "--format=tar", sha, *APP_PATHS, WEB])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        files = {}
        for entry in archive:
            if entry.isfile():
                stream = archive.extractfile(entry)
                if stream is None:
                    raise ValueError(entry.name)
                files[entry.name] = stream.read()
    return sha, files


def uv_files(binary: Path) -> dict[str, bytes]:
    """Check the pinned Linux wheel executable and collect both license files."""
    binary = binary.resolve(strict=True)
    data = binary.read_bytes()
    if hashlib.sha256(data).hexdigest() != UV_SHA256:
        raise ValueError(f"需要 Linux x86_64 的 uv {UV_VERSION}，二进制校验失败")
    (licenses,) = binary.parents[1].glob(f"lib/python*/site-packages/uv-{UV_VERSION}.dist-info/licenses")
    return {
        "安装组件/uv": data,
        **{
            f"安装组件/UV-{name}": (licenses / name).read_bytes()
            for name in ("LICENSE-APACHE", "LICENSE-MIT")
        },
    }


def assemble(uv: Path) -> tuple[str, dict[str, bytes]]:
    """Keep folder layout, provenance and installation checksums together."""
    sha, source = snapshot()
    version = json.loads(source[f"{WEB}/package.json"])["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[a-z]+\.\d+)?", version):
        raise ValueError(version)
    tag = f"v{version}"
    files = uv_files(uv)
    files["LICENSE"] = source["LICENSE"]
    for name in ("DualArmLab.html", "live.py", "THREE-LICENSE.txt"):
        files[name] = source[f"{WEB}/{name}"]
    if f"SO101 {tag}</title>".encode() not in files["DualArmLab.html"]:
        raise ValueError("HTML 版本不符，请重建并提交 DualArmLab.html")
    for name, data in source.items():
        if not name.startswith(f"{WEB}/"):
            files[f"安装组件/app/{name}"] = data
    for name in BRIDGE:
        path = f"{WEB}/bridge/{name}"
        files[f"安装组件/app/{path}"] = source[path]
    for name, target in (
        ("guide.txt", "使用说明.txt"),
        ("install.py", "安装组件/install.py"),
        ("一键安装.desktop", "一键安装.desktop"),
        ("安装备用.sh", "安装备用.sh"),
        ("NOTICE.txt", "NOTICE.txt"),
    ):
        files[target] = source[f"{WEB}/desktop/{name}"].replace(b"__VERSION__", version.encode())
    files["NOTICE.txt"] += (
        f"\nDualArmLab {tag} ({sha}), Apache-2.0.\n"
        f"uv {UV_VERSION} (Linux x86_64), Astral, https://github.com/astral-sh/uv — licenses in 安装组件.\n"
    ).encode()
    manifest = {key: hashlib.sha256(data).hexdigest() for key, data in files.items()}
    files["安装组件/files.json"] = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()
    return tag, files


def main() -> None:
    """Write a deterministic ZIP and a sha256sum-compatible sidecar file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", required=True, type=Path, help="Path to bin/uv in a dedicated venv")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tag, files = assemble(args.uv)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"DualArmLab-Offline-{tag}.zip"
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(f"DualArmLab/{name}")
            entry.create_system = 3
            executable = name in {"一键安装.desktop", "安装备用.sh", "安装组件/uv"}
            entry.external_attr = (0o100755 if executable else 0o100644) << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(bad)
    checksum = f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}\n"
    (args.out / "SHA256SUMS.txt").write_text(checksum, encoding="ascii")
    print(checksum, end="")


if __name__ == "__main__":
    main()
