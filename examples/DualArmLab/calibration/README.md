# 视觉标定离线样例

从 DualArmLab 仓库根目录执行。第一条命令只需 Python、NumPy、OpenCV 和 PyYAML。

```bash
# 复算一个像素并检查十个独立点
python scripts/DualArmLab/so101.py calibration-check --calibration-dir examples/DualArmLab/calibration --pixel 299.91627215 280.21953308 --height-mm 30

# 按板系和底座系对应点配准
python scripts/DualArmLab/so101.py calibration-check --board-pairs examples/DualArmLab/calibration/board_pairs.csv

# 使用装有 LeRobot kinematics 的环境复算固定探针偏移
python scripts/DualArmLab/so101.py calibrate-tcp --kind probe --samples examples/DualArmLab/calibration/pivot.jsonl
```

应分别得到主摄投影 `(260, −60, 30) mm`、板原点 `(260, −60, 5) mm`、探针在工具系的偏移 `(3, −2, 12) mm`。`validation.csv` 中故意设置了 0.5 mm 水平探针误差。全部为合成几何，不能给实机使用。

## 交接材料

- [现场流程与程序接口](../../../docs/DualArmLab/视觉标定与机械臂交接.md)写明矩阵方向、单位、机位和现场验收顺序。
- [J4 角度空表](j4_reference_template.csv)填独立量具方法和关节角（度），[FK 位置空表](fk_reference_template.csv)填独立工装方法和 `base_link` 下的 XYZ（毫米）。按行采样，重复定位用同一点号和相同基准。空白表不能直接采集。
- `so101.py fk-check --collect 表.csv` 采角度，加 `--probe 探针.yaml` 改为采 XYZ。`so101.py wrist-capture --report 目录` 离线核对整轮手眼采样，不用接相机或从臂。
- [手眼标定操作单](../../../docs/DualArmLab/C01-handeye.md)给出同一轮 25 组原图、位姿和留出误差的交接方法。`wrist-solve` 读取对应腕摄内参轮次和原图。本目录的示例外参仅用于检查坐标变换。
- `top_intrinsics.yaml` 与 `top_to_base.yaml` 展示主摄必填字段。腕摄文件成对提供，可在主摄通过后补交。
- [空白板点表](board_pairs_template.csv)预留五个点号。请依据实际板版图核实编号、方向和单位，另存为 `board_pairs.csv`。板系与底座系的 XYZ 填毫米。
- [空白验收表](validation_template.csv)预留两个高度、每个高度五点、每点三次。另存为 `validation.csv`。一轮只测部分点时只保留已测行，缺项不要写零。
- 个人标定文件在仓库外按版本存放，例如 `~/dualarmlab-calibration/C01/`。保留 `source: synthetic` 的原样例，实测文件单独填写 `source: real` 和实测标定号。
