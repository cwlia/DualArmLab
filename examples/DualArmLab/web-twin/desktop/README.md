# Ubuntu 桌面版构建与安装

使用者先在 GitHub Releases 下载同一版本的 ZIP 和 `SHA256SUMS.txt`。在下载目录运行 `sha256sum -c SHA256SUMS.txt`，确认通过后完整解压。离线仿真直接打开 `DualArmLab.html`。桌面版支持 Ubuntu 24.04 x86_64，安装和操作见[使用说明](guide.txt)。本目录的安装脚本是打包模板，需从解压后的目录运行。

## 从指定提交构建

在 Linux x86_64 使用 Git、Python 3.12 或更新版本及 venv。用目标分支的完整提交号或已有标签替换下列版本。发布前检查来源与提交号，避免带入个人的串口设置、标定和日志。

```bash
git clone https://github.com/cwlia/DualArmLab.git
cd DualArmLab
git checkout --detach v1.3.0-beta.2
git rev-parse HEAD
build_dir=$(mktemp -d)
python3 -m venv "$build_dir/tools"
"$build_dir/tools/bin/python" -m pip install --only-binary=:all: uv==0.13.14
cd examples/DualArmLab/web-twin
python3 desktop/package.py --uv "$build_dir/tools/bin/uv" --out "$build_dir/dist"
(cd "$build_dir/dist" && sha256sum -c SHA256SUMS.txt)
```

打包脚本使用 `git archive` 读取 HEAD 中已跟踪的页面、程序和默认配置，排除工作区临时文件。安装器优先复用可用的采集环境。包内包含启动安装所需的 uv 及许可证，缺失的 Python 和采集依赖需用户同意后联网下载。uv 来自 PyPI 的 Linux x86_64 wheel，构建时核对脚本中的二进制 SHA-256。升级 uv 时同步审核版本、哈希及许可证。

## 更新版本与页面

1. 在 web-twin 目录运行 `npm version 1.3.0-beta.2 --no-git-tag-version`（将示例替换为新版本）。`package.json` 的版本同时用于页面、安装目录、桌面图标与压缩包名。
2. 按[前端构建说明](../README.md#从源码构建)获取指定提交的 SO-ARM100 模型，使用 `npm ci` 和 `npm run build` 生成单文件 HTML，检查版本及源码差异并一起提交。构建发布包直接使用仓库中的 HTML，无需再次下载模型。
3. 从干净检出执行上述打包命令。ZIP 内的 `NOTICE.txt` 记录 Git 提交号，`安装组件/files.json` 用于安装前核对各文件。归档顺序、时间戳与权限固定，同一提交应在相同 Python、zlib、Git 和 uv 输入下重复构建并比较摘要。
4. Release 的标签必须指向该提交。上传 ZIP 和 `SHA256SUMS.txt`，测试版勾选预发布。不要提交 ZIP、uv、个人配置或测试输出到 Git。

## 验证

运行 `python -m unittest test_calibration`、`npm test`、`npm run test:live` 和 `npm run test:capture`。浏览器测试需要 Playwright Chromium 和采集环境。后者使用合成图像和模拟遥操回调。

安装测试还需要 unzip、desktop-file-utils、xdg-user-dirs、psmisc 和 curl。以下命令在临时 HOME 中复用已有采集环境，模拟弹窗和浏览器，校验启动项并请求本机页面，不启动采集。

```bash
bash desktop/check-install.sh "$build_dir"/dist/*.zip "$CONDA_PREFIX"
```

此检查不覆盖首次联网安装、桌面信任提示或硬件联调。实机验收请按[联调说明](../../../../docs/DualArmLab/运行与联调.md)另行进行。
