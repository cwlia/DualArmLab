# 主摄方块与白框复核

这是独立的视觉检查窗口。它不连接从臂，不上力，不输出抓取指令。默认不启用白框 ArUco 辅助定位。以下命令在 DualArmLab 仓库根目录执行。

## 第一次使用

Linux 桌面推荐使用 uv。首次运行需要联网下载 Python 3.12 和四项依赖，已有缓存时可离线运行。无需安装训练环境、下载数据集或复制他人的标定参数。

```bash
# 无设备、无桌面也可以先跑自检
./scripts/c01_box_check --check

# 打开合成演示窗口，按 Q 关闭
./scripts/c01_box_check
```

演示中框内两块相贴，框外两块，其中一块贴近盒沿。自检通过说明这一合成场景能识别。它不能证明真机精度。可用 `--check --snapshot /tmp/box-demo.png` 保存新截图，目标文件须不存在。

没有 uv 时可在单独环境中运行，避免和训练环境中的 headless OpenCV 混装。

```bash
# 创建 Python 3.12 环境
python3.12 -m venv ~/.venvs/dualarmlab-box
# 激活环境
source ~/.venvs/dualarmlab-box/bin/activate
# 安装最小依赖
python -m pip install -r scripts/DualArmLab/requirements-box-check.txt
# 使用该环境启动
python -m scripts.DualArmLab.box_check
```

如果中文字体不可用，窗口切换到英文。Ubuntu 可安装 `fonts-noto-cjk`。没有桌面时使用自检或离线回放。

## 接入已标定的主摄

使用 Linux V4L2，关闭其他占用主摄的窗口。按 [主摄标定流程](C01-calibration.md) 准备本工位的 640×480 主摄内参、板位及相机绑定。沿用团队目录 `~/Work/DualArmLab/图片/第NNN次标定/` 和机位配置。没有对应实测数据时只能先运行演示或回放。请勿套用其他工位的相机参数。

```bash
# 只检查当前轮标定文件，不打开相机
./scripts/c01_box_check --live --check
# 打开当前轮主摄
./scripts/c01_box_check --live
# 指定轮次和板厚的例子，按本机修改
./scripts/c01_box_check --live --round 8 --board-mm 4
```

普通轮次使用 `top_to_board.yaml`。有 `joint_capture.yaml` 时核对联合结果、原腕摄轮次和摘要，无需打开腕摄。若联合结果不完整，程序会停止并报告原因。默认板厚 4 mm，框沿高度取本轮配置，算法按 20 mm 黑方块工作。

| 操作 | 作用 |
| --- | --- |
| S | 重新读取六帧并保存原图、复核图、识别结果和回放所需参数 |
| B | 相机移动后，露出同规格五圆板与 ID7，静止读 12 帧。成功后移走板，重新摆白框。仅本次窗口生效 |
| Q 或 Esc | 退出并释放主摄 |

绿圈为框外，黄圈为框内估计，紫圈为贴近盒沿的框外方块，仅计数。橙框、虚线或“待复核”表示存在歧义，不可据此认定为空框或规划落点。白框定位与板位更新使用的标记不同，默认仅用边缘定位白框。需要双码对照时再加 `--aruco`（白框 ID 21 和 22）。

## 复算已保存的组

默认保存到本轮的 `reports/框内复核-时间戳/P01/` 等目录。运行时会打印完整路径。回放时指定包含各 P 组的父目录，结果写入新的时间戳目录。可用 `--output` 指定采集或回放输出的父目录。

```bash
# 将路径改成实际的复核目录，新版记录内含回放参数
./scripts/c01_box_check --replay "/完整路径/框内复核-时间戳"
# 旧版记录缺少相机内参，须在原工位指定原轮次
./scripts/c01_box_check --replay "/完整路径/框内复核-时间戳" --round 8
```

回放不打开相机。原图和结果含现场画面与设备参数，请保存在仓库外。识别结果固定标注 `allowed_for_motion=false`。

## 同一批原图做前后对照

在仓库根目录把 `batch` 设为包含 P01、P02 等子目录的采集目录。每组需要六帧原图和当时的参数。两次回放都会新建结果目录，按相同顺序读取原图。

```bash
batch="/完整路径/框内复核-时间戳"
./scripts/c01_box_check --replay "$batch" --strict --no-rim-lock
./scripts/c01_box_check --replay "$batch" --strict
```

- 关闭锁框时，每帧独立确认框沿，与正式选块的视觉检查对照。开启锁框时，先用两帧确认白框，再逐帧核对原始模板。位移超过 5 mm 或框沿证据不足时放弃模板并重新定位。此功能只用于只读复核。
- 实时窗口加 `--live --strict` 后，按 S 保存并检查六帧，按 R 解除锁框。可加 `--suggest-separation` 查看贴靠提示，程序不会移动方块。
- 对比每组 JSON 的 `selection`。其中 `rim_stable` 表示白框稳定，`grasp.passed` 表示有独立框外单块，`place.passed` 表示有可选落点，`passed` 表示全场视觉检查通过。贴靠方块即使能计数，也可能没有可抓的独立单块。
- 全场提示不明占用时，结合原图检查框内、框外两处。框外多块连成一片也可能触发这条提示。若预览估计与六帧检查不一致，以检查结果为准。上述各项均未验证机械臂可达性、夹爪间隙或实际抓放成功率。
