# ACT 抓取交接和联调

[采集要求与导出](抓取数采细则.md) · [实机测试顺序和日志](多方块抓放与测试.md) · [训练配置](../../configs/DualArmLab/train_act.yaml) · [接口定义](../../scripts/DualArmLab/interface.py)

**ACT 只负责把悬停在目标上方的空爪变成抬稳的持物夹爪。** 交接从 S 开始，到 H 结束。程序选目标、走到 S、验抓、决定是否重试、定位框口、持物搬运、松爪、撤离、回起点并复核入框。ACT 不打开串口、不自行松爪、不决定下一块。当前保留几何替身便于无权重时联调。

## 1　双方交付物

| 谁 | 交付 |
|---|---|
| 数采 | 独立训练和验证批次的 `dataset_pick`、`pick_qc`、清单、配置号、原始 S/H 双摄和异常记录。示例批次 `BTrain01`、`BVal01` |
| 程序 | `so101.py pick`、双摄和从臂单一执行器、S/H 条件、验抓和失败处理、`pick evaluate`、可比对几何替身和关节反馈的日志 |
| ACT | 完整 `pretrained_model/`、代码版本、训练命令、数据批次及配置、优化步数、模型选择依据、验证集误差和推理耗时、未通过的布局。按同一现场流程做抓取专项和端到端测试 |

交接前抽查两集的第一帧、G 前后、L 和最后几帧。第一帧应已到 S，末尾夹着方块抬稳，尚未开始移向白框。首批整段示教、`dataset_raw` 和 `dataset_act` 都不适用于本入口。专项数据和接口文件共用以下唯一任务文本，保留大小写和标点。

```text
Pick up the black cube from hover, lift it and hold it steady.
```

## 2　模型边界

| 字段 | 运行时送入或返回的值 |
|---|---|
| `observation.images.top` | 主摄 RGB，`uint8[480,640,3]`，0～255，未画框、未旋转 |
| `observation.images.wrist` | 腕摄 RGB，同规格，保持与录制相同的支架、曝光方向和裁剪 |
| `observation.state` | 实测六轴 `float32[6]`，时刻早于本次动作写入 |
| `action` | 六个有限绝对目标，物理单位，J6 接触保护和执行器单步限制之前的动作请求 |

轴序固定为 `shoulder_pan.pos`、`shoulder_lift.pos`、`elbow_flex.pos`、`wrist_flex.pos`、`wrist_roll.pos`、`gripper.pos`。J1～J5 以度为单位，J6 为张开百分比，0 闭合、100 全开。不要输入弧度、编码器原值、动作差分、夹爪毫米数或最终下发寄存器值。J3 工位模型修正仅用于几何计算，训练和预测向量均保留统一舵机状态。主摄到基座的估计位置、掩码、框位和 J6 电流不拼接进六维状态。

数据集读取器解码后图像为 CHW 浮点。运行时适配器接收 HWC 的原始 RGB，LeRobot 推理引擎及随权重保存的前后处理器负责转换、归一化和动作反归一化。避免二次缩放或把 OpenCV BGR 直接给策略。单帧输出形状为 `[6]`，没有 `done`、置信度或投放坐标。H 由执行器判断。多块场景以 S 的物理对中和腕摄局部图指示当前目标，模型没有目标 ID 通道，邻块选错要单列。

## 3　数据与训练

在仓库根目录执行。替换为本机批次和模型目录。数采交接的 `manifest.json` 应显示 `clip_end=H`、`derived_task` 为上面文本。对每集确认 `H - S + 1` 等于派生集帧数，`pick_qc/frames.csv` 的首尾原片映射分别为 S 与 H。训练、验证、最终验收严格分开。

```bash
# 设置两个独立数据目录
TRAIN="$HOME/dualarmlab-data/BTrain01/dataset_pick"
# 验证集只用于离线复核与选模型
VAL="$HOME/dualarmlab-data/BVal01/dataset_pick"

# 检查训练集元信息和将运行的命令，不启动训练
python scripts/DualArmLab/so101.py train --root "$TRAIN" --dry-run

# ACT 同学确认数据通过质检后执行，输出目录需尚不存在
python scripts/DualArmLab/so101.py train --root "$TRAIN" --output-dir "$HOME/dualarmlab-models/pick-v1"
```

默认配置为 30 Hz、`chunk_size=30`、`n_action_steps=1`、batch 4、10,000 步、每 2,000 步存一次。以实测显存和留出集表现选择模型。训练命令成功返回后为各检查点写入 `dualarmlab_interface.json`。若中途退出，先检查文件是否齐全。其它训练入口也要按[训练导出实现](../../scripts/DualArmLab/training.py)产出与实际训练任务一致的接口，不能给旧整段模型改标签混用。

交付完整的 `checkpoints/<步数>/pretrained_model/`，包括 `config.json`、`model.safetensors`、`policy_preprocessor.json`、`policy_postprocessor.json`、处理器引用的统计或状态文件和 `dualarmlab_interface.json`。后者保存版本、频率、图像形状、轴序、单位、动作语义和 `training_tasks`。`pick` 会检查接口、任务、特征和处理器，缺少依赖文件时先补齐原目录。

## 4　模型自测，无设备

```bash
# 使用实际选出的检查点目录，示例使用本次训练的 last
MODEL="$HOME/dualarmlab-models/pick-v1/checkpoints/last/pretrained_model"

# 合成输入冒烟测试，检查模型、接口和处理器
python scripts/DualArmLab/so101.py rollout --policy "$MODEL" --device cuda --samples 10

# 先测真实验证集前 10 帧，CPU 工位可把 cuda 换为 cpu
python scripts/DualArmLab/so101.py pick evaluate --policy "$MODEL" --device cuda --root "$VAL" --episode 0 --limit 10

# 再逐帧检查完整一集
python scripts/DualArmLab/so101.py pick evaluate --policy "$MODEL" --device cuda --root "$VAL" --episode 0

# 逐集重置策略，对照整个验证集，按帧汇总误差和 P95 耗时
python scripts/DualArmLab/so101.py pick evaluate --policy "$MODEL" --device cuda --root "$VAL" --all-episodes
```

读取输出目录里的 `evaluation.json`。逐轴 `mae` 为度和百分点，`rows` 包含当前状态、示教动作、模型动作、时延和越界说明。`p95_ms` 统计单次推理，不含摄像头、视频解码与舵机写入。30 Hz 的单周期约 33.3 ms，部署前同时观察真实动作更新率。无效预测先排查轴序、单位和归一化。验证时始终使用记录的下一帧状态，不会把模型动作回灌。离线误差、随机权重冒烟和几何替身通过均不能推出实抓成功率。

## 5　真机交接

先按[工位测试](多方块抓放与测试.md)做主摄选块、双摄只读预检、几何替身单块基线。核对同机标定、视野、S 开度和腕摄外观。下列每条 `run` 都是独立运行，需要现场口令。上一步卸力清场后再继续，安排看护，提前确认停止手段。不要用 `rollout --execute` 或 `replay --execute` 代替这里的抓放流程。

```bash
# 预演采用与 --policy 默认值一致的 1 倍速度，不上力
python scripts/DualArmLab/so101.py pick preview --until grasp --speed 1

# 首次只测从悬停接管到 H，输入 GRASP 后才执行，到 H 保持
python scripts/DualArmLab/so101.py pick run --policy "$MODEL" --device cuda --until grasp --seconds 25 --execute

# 单块完整抓放，输入 PLACE 后才执行，默认不重试
python scripts/DualArmLab/so101.py pick run --policy "$MODEL" --device cuda --until place --execute

# 验证单块后再测多块和一次空抓重试
python scripts/DualArmLab/so101.py pick run --policy "$MODEL" --device cuda --until place --blocks 2 --retries 1 --execute
```

`--policy` 默认保留 1 倍规划速度。`--scripted` 默认 2 倍，对照测试时用相同的 `--speed 1`。预演、示教和对照基线应采用相同档位，避免接手姿态分布变化。

在 `grasp` 终点可能仍在夹持。出现 `HELD` 仅在现场确认已夹稳后输入。停住时先按终端提示处理持物、支撑手臂并远离关节夹口，再输入 `RELEASE` 卸力。中断卸力时物体和手臂都会有下落风险。

| 阶段 | 约定 |
|---|---|
| 接管 | 到 S 以后清空策略状态，等待两路新图。预张开默认 20%，中点目标在方块顶面上约 75 mm。到位检查见工位测试 |
| 推理 | 单个在途请求，30 Hz 目标策略周期，60 Hz 目标执行节拍。每次只用动作块首步，旧请求未返回时维持前一目标。图像和关节采样时差上限 50 ms，数据或结果年龄上限 200 ms |
| 动作 | 跟踪实际状态。J1～J5 单次原始请求相对上一命令跳变超过 15°、非有限值、开度超范围、越过本次目标区或净空检查都会停止。接触后由[执行器保持和减压](多方块抓放与测试.md#看懂闭爪时的-j6-反馈)，策略不能自行开爪放置。用 `records[].j6_contact` 查看接触时的开度、保持目标和反馈 |
| 交还 | 经过桌面上 24 mm 内的低位，夹持并抬升至桌面上 76～125 mm，连续六次稳定。J6 接触与 5%～15% 实测开度加视觉或现场复核决定抓取结果。停止并排空旧推理，后续动作归程序 |
| 异常 | 只有确认空爪且显式开启重试才重新观察并重置模型。超时、滑脱、净空不足或身份不明均停止。仅投放任务要求白框定位一致。下次接管不能沿用上集动作队列 |

## 6　调试入口与回传格式

[策略适配器](../../scripts/DualArmLab/pick/policy.py)实现 `Driver.start(route)`、`step(obs, view)`、`stop()`。`Feedback` 带六轴实测状态、单调时间戳和接触状态，`View` 带两路 RGB 与纳秒时间戳。`step` 返回下一条绝对目标或 `None`，不能自行操作硬件。标准 ACT 检查点直接传 `--policy` 即可。若需调试替代策略，可在离线测试中把实现相同协议的对象注入 [Task](../../scripts/DualArmLab/pick/task.py)，参考[离线测试](../../tests/scripts/test_DualArmLab_pick.py)。

定位问题时按 `target → S → takeover → prediction → handoff → verified → drop_plan → aligned → release_authorized → placed` 查本次 `pick_*.jsonl`。`prediction` 带源状态、双摄时间戳、结果年龄和模型输出。执行帧的 `driver_action` 是策略请求，`action` 是任务层处理后的目标，`action_sent` 反映执行器最终下发。把模型请求与同次反馈分开看。若 `verified` 为 `operator_j6`，记录需要人工确认的原因。

回传模型路径和版本、数据与机位编号、布局、首抓结果、补抓、H 证据来源、撤离入框结果、停止阶段、双摄关键帧、日志目录和复现命令。先看本轮 `result.json`。`prediction_age_p95_ms` 从最早输入时间算到取回输出，包含采图和调度等待，与离线 `p95_ms` 的模型耗时分开记录。优先判定失败属于选块、S 误差、ACT 抓取、验抓还是搬运。建议先用同一摆法比较几何替身和 ACT，再按五组冻结布局各 4 次独立测试，预先约定首抓和整程通过线。
