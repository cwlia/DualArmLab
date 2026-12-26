# 单块自动抓取

在已安装 DualArmLab 依赖的 Linux 图形桌面打开仓库根目录，执行下面的命令。服务仅监听本机随机端口。打开孪生主页或「自动抓取」页不会连接设备。预览需要 GNOME Terminal，完整取放还需要 CUDA 和匹配的原版 0704 策略。

```bash
python -B examples/DualArmLab/web-twin/bridge/auto_server.py
```

## 本机配置

在 `~/.config/DualArmLab/auto.json` 保存工位配置。以下为占位示例。不要将真实配置、权重、标定或日志提交到仓库。

```json
{
  "folder": "/path/to/station",
  "calibration": "主摄实测标定 ID",
  "calibration_round": 1,
  "policy_sha256": "已确认的原版模型 policy/aligned.json 的 SHA-256",
  "follower": "从臂在 /dev/serial/by-id 下的设备名",
  "top": "主摄在 /dev/v4l/by-id 下的设备名",
  "wrist": "腕摄在 /dev/v4l/by-id 下的设备名",
  "fit_px": 1.25
}
```

- `folder` 下保留原工位的 `图片/`、`data/hover_trial.json` 和关联实测文件，并放置完整的 `policy/`。先按项目流程配置双摄和从臂。双摄要求 640×480、30 FPS。主摄移动后应重新建立实测对照。
- 原版增量 ACT 只负责 S 到 H。标定、舵机、几何、开度和速度必须通过适配器绑定。不要通过替换指纹或示例数值绕过检查。主摄轮廓容差默认 1.25 px，已单独复核的工位可显式设置 1.5 px，仅对本页进程生效。
- 同一时间只使用一个设备入口。先结束其他遥操、采集或抓取进程并确认已卸力。跨圈会阻止本页继续，本页不清圈。

## 现场操作

1. 摆好盒外单块和空盒，空爪、设备停稳且已卸力。点「开启预览」，检查双摄和本轮标记图。预检失败时查看原因，处理后点「重新识别」。可复用双摄。首次请求完整取放才加载模型，运动前取消或复拍失败后可在同一会话复用。
2. 核对选块、投放点 B、路径与人员净空、线缆和断电条件。仅悬停选「仅到 S 点」，在现场终端按提示输入 `HOVER`。单次取放选「完整取放」，在现场终端输入 `PLACE`。上力前会再次核对画面和起点。
3. 完整取放到达 S 后，目视确认对中、下方净空才输入 `PICK`。验抓通过后由程序入盒、撤离和复核。仅在终端提示且确实夹稳时输入 `HELD`。没有自动补抓。
4. 「停止运行」请求停止后续动作。页面失联约 8 秒同样触发停止检查。网页按钮不能替代现场急停。若终端提示保持上力，按提示托稳手臂、避开夹口，输入 `RELEASE`，核对卸力回执。不要关闭现场终端来结束任务。控制进程异常退出时必须现场核实设备状态。
5. 最近记录及 `~/dualarmlab-logs/pick-panel/` 保存每次独立预检和执行结果。只有日志确认任务完成、入盒计数为 1 且卸力已核对，才报告完整取放成功。

## 离线检查

```bash
python -B -m unittest discover -s examples/DualArmLab/web-twin/bridge -p test_auto.py
```

面板测试使用模拟终端和临时文件。控制侧的 `tests/scripts/test_DualArmLab_pick_panel.py` 使用内存总线。离线测试不验证工位精度、CUDA 实时时延或实机成功率。
