# C01 腕摄 Eye-in-Hand 标定

适用于随从臂 `gripper_frame_link` 一起运动的刚性腕摄。两台相机新采集统一使用 **640×480 原始像素**。主摄与腕摄各自标定。旧的高清轮次保留作离线复核，不能将高清相机矩阵直接用于 640×480。

## 1　先确认安装和环境

- 机械臂组确认腕摄与工具帧刚性连接，尤其确认转动 J5 后两者之间没有相对运动。若支架在 J5 上游，必须先更正安装或共同重新定义参考帧。卡尺量得的镜筒距离和腕摄像素准星不能代替手眼外参。
- 在仓库根目录运行。内参采集用带图形界面的 OpenCV、NumPy 和 PyYAML。采集手眼配对时需要团队的 LeRobot、串口读取及 Placo 正运动学环境。离线求解不需要接通机械臂。
- 用 `python -m scripts.DualArmLab.calibration.field devices` 核对实际 USB 口。在用户目录配置 `~/Work/DualArmLab/data/calibration/camera_ports.yaml`，或执行 `python -m scripts.DualArmLab.calibration.field pair --top-port 主摄口号 --wrist-port 腕摄口号`。端口号取自 by-path，示例为 1.3。先分别预览核实机位，关闭其他采集窗口。

## 2　腕摄内参

支撑并固定腕部，移动五圆板。每张保持五圆和方向码 ID7 全部可见。覆盖近远、中心及可用边缘，左右及上下倾斜。不要改变镜头对焦或裁剪。下例按实测同排圆心距 42 mm、腕摄第一轮演示。实际使用本机实测值和终端打印的轮次。

```bash
# 查询腕摄实际输出模式
python -m scripts.DualArmLab.calibration.field wrist probe
# 按实测圆心距新建内参轮次
python -m scripts.DualArmLab.calibration.field wrist start --printed-center-distance 42
# 按 s 保存约 30～40 张，按 q 退出后求内参。若要续拍使用 wrist more --round 1
python -m scripts.DualArmLab.calibration.field wrist fit --round 1
# 另采独立验证图，不混入拟合组
python -m scripts.DualArmLab.calibration.field wrist independent --round 1
# 另拍至少 10 张有效新姿态，按 q 退出后检查
python -m scripts.DualArmLab.calibration.field wrist check --round 1
```

核对独立图检测和误差。结果保留在 `~/Work/DualArmLab/图片/腕摄/第001次标定/`，内参文件用于本地求解，最终交接使用第 4 节导出的团队格式。

## 3　固定标定板，采 20 + 5 组静止姿态

将五圆板平放并固定在桌面上，Q03 为原点。保持底座、标定板、相机安装及对焦不动。机械臂组全程支撑从臂，确认可以安全手动示教。程序通过团队 `pose.read_follower(FollowerFK(), manual=True)` 只读从臂，检查卸力、校准和模式，不下发运动、改力矩或改写关节零位。不要同时运行另一个占用串口或腕摄的程序。

```bash
# 先核对 --round 对应的腕摄内参，再启动采集窗口。无窗口时加 --no-preview
python scripts/DualArmLab/so101.py wrist-capture --round 1 --session W01

# 可选，在另一终端查看姿态提示，不会再打开相机和串口
python -m scripts.DualArmLab.calibration.handeye_guide --round 1 --session W01
```

1. 确认腕摄画面，点「确认示教并连接从臂」。每次换姿态，停稳后按回车或 S，以正式组数增加为准。失败时重采当前编号，Q 退出。终端模式按提示确认，回车采样，p 看关节，q 退出。相同轮次和会话名可以续采。若板、底座、安装或模型变动，另开会话。
2. P01～P20 用于求解，保持整板入镜，覆盖不同距离、左右位置和多种朝向，至少绕两个不平行轴转动。避免只平移或只绕一个轴旋转。不要强扳关节，碰到阻力或线缆拉紧就停止。
3. P21～P25 使用另外五个未参与求解的姿态，覆盖工作区中心和周边。按编号预先划分，禁止看误差后调换分组。采集时不要用活动爪或爪尖触碰圆心。
4. 新会话统一存 `pairs.jsonl` 与 `wrist_0001.png` 至 `wrist_0025.png`。每行保存离画面最近的实测 FK、完整静止窗口与图片摘要。窗口前后 FK 的原有筛查为 1 秒内变化不超过 1 mm 和 0.5°，相邻画面五圆偏移不超过 2 px。图像时刻为本机取帧完成时刻，无法代表硬件曝光时间。详见[配对字段与时差](视觉标定与机械臂交接.md)。

**看到 J4 诊断提示时，换姿态重采当前编号。** 新会话的图形和终端模式都只在主动采样时保存诊断。整个静止窗口仅 J4 超出模型范围且通过静止和时序检查时，原图和读数另存到 `diagnostics/`，不占 20 + 5 组名额，也不参与求解。其他关节越界、未停稳或时序异常时不保存。

原命令 `python -m scripts.DualArmLab.calibration.handeye collect --round 1 --session W01` 与上述终端模式共用采集实现。旧 `P01/pair.yaml` 和 `P01/raw.png` 会话可原样续采、求解，仍拒绝所有越界姿态。不要在同一目录混用两种布局。

```bash
# 新会话的目录以采集程序打印的路径为准
PAIRS="$HOME/Work/DualArmLab/图片/腕摄/第001次标定/手眼标定/W01"
# 传入会话目录，离线检查正式配对和诊断统计。不会启动从臂或相机
python scripts/DualArmLab/so101.py wrist-capture --report "$PAIRS"
```

## 4　求解与交付

统一使用 4×4 齐次矩阵，平移列单位 m。团队 `T_base_tool` 从 `gripper_frame_link` 到 `base_link`。每幅图由 solvePnP 求板到腕摄的 `T_wrist_board`，将毫米平移除以 1000 一次。按 [OpenCV 手眼标定接口](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) 将上述两者依次作为 gripper2base 和 target2cam。使用 PARK 方法求相机到工具的 `T_tool_wrist`，不再求逆。

使用同批主摄交接文件中的 calibration_id。若尚未生成主摄交接包，先核实计划配对的 **640×480 主摄轮次**，其 setup_id 就是该批交接号。下例的第 007 轮只作示例，请替换为实际轮次。

```bash
# 选择本批次对应的主摄轮次
TOP="$HOME/Work/DualArmLab/图片/第007次标定/setup.yaml"
# 从主摄配置提取真实交接批次
BATCH=$(python -c 'import sys,yaml; s=yaml.safe_load(open(sys.argv[1])); assert s["image_size"]==[640,480] and s["camera_role"]=="top" and not s["synthetic"]; print(s["setup_id"])' "$TOP")
# 使用腕摄第 1 轮、本次固定板会话和同批主摄编号离线求解
python scripts/DualArmLab/so101.py wrist-solve --round 1 --session W01 --calibration-id "$BATCH"
```

如果机械臂组发来的是独立目录，把上面命令的 `--session W01` 换成 `--pairs-dir "$PAIRS"` 即可。视觉组原生 `handeye solve` 同样支持这两种参数。两种入口都直接用原图复算板位姿。新会话会核对相机、板号、成像模式和已记录的内参摘要。与主摄批次已绑定的会话需使用原编号，未绑定的会话在求解时明确指定。每次在配对目录内新建 `result-时间戳/`，保留配对原图和记录以便复算。个人数据不进入 Git。

| 文件 | 核对内容 |
|---|---|
| wrist_intrinsics.yaml | V1，camera=wrist，原始 640×480，K、D 和相机身份 |
| wrist_to_tool.yaml | tool_frame=gripper_frame_link，length_unit=m，T_tool_wrist |
| handeye_errors.yaml | 训练组和留出组每个姿态的平移误差、旋转误差、RMS、最大值，原图和 FK 记录摘要 |

对每个姿态计算 `T_base_board = T_base_tool @ T_tool_wrist @ T_wrist_board`。新会话只用前 20 组的平均平移和正交化平均旋转确定固定板参考。后 5 组逐一与该参考比较。旧清单按原 `split` 复算，例如 15 组拟合和 5 组验证。报告的 `held_out` 对应清单中的 `validation`。平移误差以 mm 报告，旋转误差以度报告。检查是否有特定方向偏差。团队尚未指定手眼验收阈值，程序不自动宣告实机合格。固定板一致性不能证明主摄到底座的绝对定位误差。

复核后将腕摄两个 YAML 与同批主摄两个团队格式 YAML 放入仓库外的全新交接目录，保留误差报告。用 `python scripts/DualArmLab/so101.py calibration-check --calibration-dir 交接目录 --json` 核对。主摄尚缺基座实测时不要补造 top_to_base.yaml。
