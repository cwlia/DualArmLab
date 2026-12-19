#!/bin/bash
# Smoke-test a trusted local build using an existing capture environment.
set -euo pipefail
archive=$(realpath "${1:?ZIP path required}")
environment=$(realpath "${2:?Path to a dualarmlab environment required}")
test -x "$environment/bin/python"
work=$(mktemp -d)
server=
cleanup() {
    if [ -n "$server" ]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
export HOME="$work/临时 用户" XDG_RUNTIME_DIR="$work/runtime"
export XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
export PATH="$work/bin:$PATH"
mkdir -p "$work/bin" "$XDG_RUNTIME_DIR" "$HOME/miniforge3/envs" "$XDG_CONFIG_HOME" "$HOME/桌面"
ln -s "$environment" "$HOME/miniforge3/envs/dualarmlab"
echo 'XDG_DESKTOP_DIR="$HOME/桌面"' > "$XDG_CONFIG_HOME/user-dirs.dirs"
cat > "$work/bin/zenity" <<'END'
#!/bin/sh
case "$1" in
    --progress) cat ;;
    --question) exit 1 ;;
    --error) echo "$@" >&2 ;;
esac
END
printf '%s\n' '#!/bin/sh' 'echo "$1" > "$HOME/url"' > "$work/bin/firefox"
printf '%s\n' '#!/bin/sh' 'exit 0' > "$work/bin/gio"
chmod +x "$work/bin/"*
unzip -qq "$archive" -d "$work/解压 测试"
cd "$work/解压 测试/DualArmLab"
desktop-file-validate 一键安装.desktop
sh 安装备用.sh
desktop-file-validate "$HOME/桌面/"DualArmLab-Capture-*.desktop
app=("$XDG_DATA_HOME/DualArmLab/"v*)
test "${#app[@]}" = 1
/usr/bin/python3 "$app/run.py" --launch &
server=$!
for _ in {1..100}; do
    if [ -s "$HOME/url" ]; then break; fi
    sleep 0.1
done
url=$(cat "$HOME/url")
[[ $url =~ ^http://127\.0\.0\.1:[0-9]+/$ ]]
curl --noproxy '*' --max-time 15 -fsS "$url" > "$work/page"
for marker in 'id=zero' 'id=live>实机采集' 'id="reviewToggle"' 'id="confirmRun"' 'id="startRun"' "${app##*/}"; do
    grep -Fq "$marker" "$work/page"
done
echo 'PASS: installed desktop bridge, version and controls'
