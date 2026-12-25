# 固定基座双臂实验：URDF 驱动与解析 IK

这里不替换纯手版。输入为同一视频的浮腕教师、冻结目标、原支架初态和 Bench2Dex 双 iiwa7 + Sharpa URDF。每侧 7 个臂关节和 20 个指关节，顺序为左臂、左手、右臂、右手；两侧 thumb_MCP_AA 和 pinky_CMC 从模型中锁零，保留连杆。54 维是动作接口，不代表动力学与 Isaac 一致。

## 50 条仿真示范与八卡训练

同一视频、标定、物体初态与任务目标下，DeepSeek Harness 给出双肘旋转角、左手接近距离和 Y/Z 偏移的采样范围与种子。每个候选重新求解 IK、执行 MuJoCo 动力学并复播，不是 50 次真人采集。左手小指 PIP 的指令留出 0.015 rad 余量，不改变关节限位或验收容差。力是仿真接触法向力，不是实测触觉。

在独立版仓库执行 `source scripts/giga.sh`。以下均为 `python -m ego2skill.bimanual.<模块>` 的参数，工作目录应是与教师运行同级的新目录。仅 design 和 audit 需要 Magpie 转发。每次只审未裁决的候选；不要复用旧 verdict。

1. `design --output "$work"` 生成计划。依赖同一 runs 下的 stand_touch_01、stand_ik_02、stand_robot_a01 和 stand_live_05。
2. `campaign --root "$work" --start 0 --stop 16 --workers 16` 取 512 点拉丁超立方中的半开区间；追加批次不能重叠。可选的只读 shared.mjb 必须与当前模型序列化结果逐字节一致。
3. `selection render --root "$work" --ids $(seq 0 15) --workers 8` 仅处理物理合格项，输出 30 Hz 训练图像、接触定位、三视角关键帧和证据哈希。需要可用的 OSMesa。
4. `selection audit --root "$work" --ids 0 1` 使用实际合格编号，每条独立一次请求。原始验收、意图与复播全部通过后，运行 `selection publish --root "$work"` 按编号选取 50 条，检查指令重复并写入 selection.json 与 manifest.json。
5. 在本机仓库根目录执行 `bash src/ego2skill/bimanual/harness50.sh my_campaign new_fit`。两个参数是远端 runs 下的目录名。默认只校验已发布的 50 条示范并调用一次 DeepSeek。配置方法见[项目首页](../../../README.md#start)。明确授权后追加 `--launch`，宿主复核清单和哈希，再派发到已有云端 worker。

八卡训练为每卡 16、全局 128，目标 10,000 步，每 2,000 步保留 `trainable-<step>.msgpack` 和滚动恢复状态。臂预测增量，手预测绝对角。首条首块动作预检不等同于闭环验证。

`--gpu-resident` 要求基座、可训练参数和 Adam 状态驻留显存，关闭 Gemma、SigLIP 和 XLA 重算。写盘复制不属于训练卸载。首次更新时核对显存峰值。云端命令受理不代表训练成功，请查看 `<run>.harness/dispatch.log`、`<run>.cloud50.status` 和 `<run>.cloud50.log`。

## 方案 A 的实测结果

**已通过双臂教师验收。** `stand_robot_replay_a05` 的 execution、process、result、intent 均为 pass，task_success=true。独立 DeepSeek 审核使用 dsv41ultra、max，首轮 8 次请求及原会话续答 1 次请求均返回 HTTP 200，但两轮最后回复在 16,384 token 处耗尽。授权后在同一会话以 65,536 输出上限追加一次无工具请求，桥接和远端日志均确认请求上限，非实际用量。5 条冻结标准均通过，保留原始用量与 5 条限制意见。右轨持握有约 16 mm 和 0.45 rad 滑动，左手间歇接触，未证明插孔、锁扣闭合或撑杆脱扣。禁止对已有裁决的目录再次续审。

`stand_supervision_a05/episode.npz` 和 `manifest.json` 已发布至共享盘项目的 `runs/` 和本机工作区 `reproduction/results/`。10 个源文件哈希通过，36 个字段形状及浮点有限性通过；机器人图像、实测关节、控制量和下一帧 12 区法向力与训练读取值逐元素一致。双手各 189 帧有直接跟踪，左/右手有效分区占比约 95.9%/100%，掩码仅代表投影在画面内，不等于无遮挡。数据包 SHA-256：`3a6ce96aa02f4b0ebe0e8199031f42db65da0aa1fa1dbb06c2e264376c1d6915`。

`stand_robot_replay_a04` 是关节驱动的教师。1 kHz 仿真 6,267 步、6,268 个状态，10/10 目标、4/4 交互、5/5 协作通过，右轨直接支撑未中断，最小法向力 0.163 N。最大穿透 2.906 mm，没有机械臂禁碰或碰桌，完整重放误差为 0。最大速度约为额定速度的 52.13%，软限位最大超出约 8.17×10⁻⁶ rad，低于 10⁻⁵ rad 验收容差。左手一个关节有 13 步饱和，54 轴力矩未超限。

右手持续支撑与左手接触推动是不同要求。左手两个操作阶段内接触覆盖约 21.7% 和 29.5%，不是持续抓持。不能据此断言卡扣闭合、撑杆脱扣或实现真机复现。

- `scene` 仅额外排除两侧基座与直接连接的第一连杆，其他碰撞掩码未改。臂及手指逐关节读取 URDF effort，去掉被动重力补偿。臂控制将重力及速度偏置前馈写入位置命令，在总力矩限制内执行。54 个执行器正、反向饱和测试均达到各自额定值。记录的 drive_torque_nm 是控制步驱动力矩，不是接触腕矩。
- `swivel` 使用本例搜索选出的固定基座、25°/50° 肘平面角和解析运动学。左腕在接触前留出 55 mm 空间，左指目标距离软限位至少 0.003 rad；右拇指 MCP_FE 取 0.45 rad，4.0–4.5 s 增加 0.05 rad 对掌，后段微调右腕。没有改支架初态、阶段时钟或通过标准。program.json 保留原腕提案与任务定义，实际腕目标见 ik.npz，执行命令和实测关节见 trajectory.npz。
- 失败对照：`a01` 为换驱动后的首次测试，`a02` 左手过早碰杆、仅 8/10，`a03` 虽达 10/10 但有 232 个状态失去右轨直接支撑。均不应进入训练。

### 末端定位与回放对照

`a04` 初审生成时达到 token 上限；在相同会话补全后第 3 条仍为 unverified。仅凭折臂本体的接触力无法区分中段与带孔末端。因此保留 a04 的否决训练状态，按同一组指令在新目录 `stand_robot_replay_a05` 重放。两次的场景、轨迹、接触力和训练图像各自 SHA-256 完全相同。

`tips.py` 从初始状态逐步推进，用各状态的积分向量和原始左手直接接触力校验，再把接触点变换至以铰链为原点、+Z 沿折臂指向末端的局部坐标。两根折臂均由两侧纵梁、九根横梁和独立的末端帽组成。接触的是距铰链 118.91–124.71 mm 的独立末端帽，不代表插入了孔内。原始记录见 `tip_points.npz`，每个接触点一行；首末时间不代表连续接触。

| 折臂 | 左手触点 | 末端受力状态数 | 首末时刻 (s) | 法向力峰值 (N) | 首末接触时铰链角 (rad) |
| --- | --- | ---: | --- | ---: | --- |
| leftArm | 中指近节 | 748 | 2.633–3.638 | 1.348 | 0.778→1.106 |
| rightArm | 中指中节 | 679 | 2.871–3.733 | 2.831 | 0.780→1.143 |

`rate_check` 单独测试 30 Hz 教师端点。在初始控制量与每段末指令之间线性插值，得到 6,267 条 1 kHz 控制，不重置中间状态。相对原控制最大差 0.0162 rad，右轨支撑零中断，5/5 终态目标满足。它没有重新验收全部过程或意图，也没有运行策略。

## 复跑

在开发机项目仓库内运行。使用新目录，不要覆盖历史版本。需要原试验资产、标定、已验收的浮腕轨迹和 TouchAnything 结果。固定基座和动作参数只适用于本例。机械臂网格来源及版本见共享盘 `assets/iiwa7/meshes/collision/SOURCE.txt`。

```bash
set -eo pipefail
umask 077
source scripts/giga.sh
project="$D2S_PROJECT"
export TMPDIR="$(mktemp -d "$project/tmp/iiwa.XXXXXXXX")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
episode="$project/runs/stand_live_05/episodes/000"
teacher="$project/runs/stand_ik_02/episodes/000/verified/attempt_0"
urdf="$project/../touchwam/benchmarks/dex2bench_dataset/Robots_p/kuka+sharpa/multi_iiwa7_with_sharpa.urdf"
run="$(mktemp -d "$project/runs/robot.XXXXXXXX")"
trial="$run/trial"
python -m ego2skill.bimanual.scene --scene "$episode/../../assets/inputs/scene.xml" \
  --urdf "$urdf" --meshes "$project/assets/iiwa7" --output "$run/robot"
python -m ego2skill.bimanual.swivel --episode "$project/runs/stand_touch_01/dataset/episode.npz" \
  --teacher "$teacher/program.json" --robot "$run/robot" --output "$run/proposal"
python -m ego2skill.bimanual.rollout --robot "$run/robot" --teacher "$teacher" \
  --program "$run/proposal/program.json" --ik "$run/proposal/ik.npz" --output "$trial"
python -m ego2skill.bimanual.review --episode "$episode" --trial "$trial"
python -m ego2skill.bimanual.render --model "$trial/scene.mjb" \
  --trajectory "$trial/trajectory.npz" --output "$trial/train_view" --preview
```

不传 config 时 review 仅对达标轨迹渲染对比图、视频和校验清单，不调用模型。独立复核使用主 README 中的本机 Magpie 桥接，将远端命令改成 `python -m ego2skill.bimanual.review --episode ... --trial ... --config config/llm.example.json`，传入本次绝对路径；仅在已授权时执行，有费用，不复用旧意图。未通过四项验收的 trial 不能训练。

仅当请求全部成功但以 max-tokens 截断或明确报告因输出长度耗尽而空答、且没有拒绝记录或裁决时，可在核对用量与授权后加 `--resume` 补全一次。若前两轮均因长度耗尽，须显式授权 `--resume --max-tokens 65536` 才能做最后一次补全。此时本机桥接使用 `--tokens 65536 --requests 1 --bytes 6000000`，其他阶段默认额度不变。续答不调用工具、无自动 JSON 修复，每轮独立记账，保留旧预算。不得用此选项更改已作出的裁决。

### 监督数据与微调

接续上述变量，在共享盘的项目环境中执行。导出器拒绝未验收的双臂示范，校验旧数据哈希、左右手与六区顺序及源视频时间。使用 `manifest.json` 查询轴定义、单位、来源和字段角色；不要将 `reference_*` 或 `target_*` 当作当前机器人输入。

```bash
python -m ego2skill.bimanual.rate_check --trial "$trial" --output "$run/rate_check.json"
python -m ego2skill.bimanual.export --trial "$trial" \
  --human "$project/runs/stand_touch_01/dataset/episode.npz" \
  --output "$run/supervision" --temp-root "$TMPDIR"
pi="$D2S_BASE/pi05"
(
  export PYTHONPATH="$PWD/src:$pi/openpi/src:$pi/openpi/packages/openpi-client/src"
  export OPENPI_DATA_HOME="$pi/cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
  nice -n 12 "$pi/.venv/bin/python" -u -m ego2skill.bimanual.train \
    --trial "$trial" --images "$trial/train_view/images.npz" \
    --checkpoint "$pi/checkpoints/pi05_base/params" --steps 3 --output "$run/fit"
)
python -m ego2skill.bimanual.preflight --fit "$run/fit"
rmdir "$TMPDIR"
```

30 Hz 的 189 帧对应 188 次转移。人手侧保留 RGB、每侧 21 个三维点、跟踪标志及 TouchAnything-v2 分区概率、强度与有效掩码；它们是离线视觉估计。机器人侧保留图像、54 维实测关节和控制目标、驱动力矩、分区法向力与三轴力、腕矩、区间峰值及冲量。关节量用 rad，力用 N，力矩用 N·m。机器人载荷来自仿真，不能作为人手传感器实测值。时序对齐不能证明两者在同一时刻的接触完全相同。

训练直接读取与导出器相同的机器人原始文件，15 步窗口共 174 个。动作目标采用混合编码：双臂 14 个关节预测位置增量，首步相对当前测量位置、后续步相对上一条机械臂位置指令；双手 40 个关节预测绝对位置。模型内部仍对 54 维目标分别按动作统计量归一化，推理时将机械臂增量累加为绝对位置命令，手部通道直接还原。固定随机噪声对比零更新、拟合后和磁盘重载的首个动作块；首块属于训练示范，不能估计泛化。训练目录里的 `trainable.msgpack` 仅含 LoRA 和力头，需另备基座与 `config.json`，不含优化器状态。力头使用带噪未来动作做辅助监督，不是独立视觉测力器。

## 历史对照

- 首次试跑采用直立基座 IK 和仅锁零的抓持提案。6,267 个物理步，重放误差 0；仅 2/10 个目标通过，有 464 个采样未直接支撑右轨，存在碰撞、超速及关节越限。不能据此宣称完成双臂复现。通用流程中的 process 只表示跑完，机器人额外核对各阶段、协作和连续支撑，保存通用判定供比较。
- 仅对机械臂运动学限速时，最大腕位置误差约 65 mm、角度误差约 1.09 rad。不能用这些姿态直接拼接浮腕教师的载荷或成功标签。
- 原诊断模型手部没有力矩上限，两侧基座与相邻首连杆在九个 A1 取值下均有约 9.99 mm 固定几何重叠。方案 A 未采用 Bench2Dex 关闭整体自碰撞的 Isaac 配置。

## 各模块

1. 在仿真环境运行 `python -m ego2skill.bimanual.scene --help`。输入原标定 XML、URDF 和网格根目录。生成新的中性基座模型、XML 以及含 58→54 映射和速度上限的 layout.json。
2. `grasp.lock_targets` 生成锁零提案；`ik` 从每帧实际腕姿拟合基座及双臂关节。使用 `--upright` 约束基座，`--speed-limited` 限速，`--seed-ik` 复用前一次解。改腕姿后需重新计算 IK。
3. `rollout` 读取 `--robot` 模型目录、`--teacher` 原仿真 trial、`--program` 锁零方案、`--ik` 关节解及新的 `--output`。按名称取支架初态，关节驱动推进，记录 1 kHz 原始状态与命令。只有符合物理与任务检查的候选才重放提取分区载荷。新轨迹需独立完成意图复核，不能沿用浮腕审核。
4. `render` 从双臂场景及该次 trajectory.npz 渲染 30 Hz、224×224 RGB；`--preview` 可另存预览。使用独立输出目录，不写回旧视频。
5. `train` 在 OpenPI 环境中读取 `--trial`、同一次渲染的 `--images`、`--checkpoint` 基座 params 目录、`--steps` 及新 `--output`。未验收、未复核、浮腕示范均拒收。使用 `preflight` 先把模型输出的混合目标解码成绝对位置，再与降采样教师比较目标范围和指令变化率；它不执行动作，也不代替闭环验证。

## A05 训练实测

共享盘 `runs/stand_pi05_lora_a05/` 与本机 `reproduction/results/stand_pi05_lora_a05/` 保存同一组权重和验证结果。开发机 使用 CPU、固定种子 42、15 步预测、学习率 1e-4 和力损失权重 0.1。174 个重叠窗口中采样了 15、134、113 号窗口，实际反传 3 次，损失分别为 1.2310、2.3084、1.3998。每步窗口和噪声不同，不能按这三个值推断收敛。

- 25 组目标权重按层展开配置了 385 个 LoRA 投影，合计 47,231,040 个参数，另有 12,300 个力头参数。磁盘回读确认 381 个投影的初始零 B 因子有变化。其余 4 个均在语言前缀最后一层（下标 17）：Q、注意力输出、MLP 门投影和线性投影。当前损失仅读取动作后缀；最后一层前缀 K/V 仍参与后缀计算，但其 Q、输出和 MLP 不再经下一层传向后缀。不能把配置覆盖解释成 385 个投影均有梯度更新。
- `fit.json`：固定噪声下，对照首个动作块的 MAE 为 0.236397 rad，拟合后为 0.234988 rad，拟合与重载输出最大差 0。两者只在本条示范上比较。适配器与力头 `trainable.msgpack` SHA-256：`c3c28f4e4475240470915a0d7d66cb1dd4975df1edeff30d74bf96dbf027793c`。
- `preflight.json`：首块 15×54 个指令值中，77 处位置越限，最大超出 2.018 rad；108 处指令变化率超限，最大为额定速度的 24.49 倍。两种计数可能重叠。相同区间教师两类均为零。指令变化率并非实际关节转速。**策略未通过预检，不进入闭环，不用于真机。**

## 共享 GPU 微调

`--devices 8` 使用同一数据并行逻辑，全局 batch 为 8。174 个窗口不能整除 8，跨轮保留尾部窗口，下一轮先取不重复的窗口补齐批次。218 步共 1,744 个窗口样本（10 轮加 4 个）；870 步则为 40 轮。设备数变化时使用新目录，不直接恢复双卡断点。

双卡使用单机 JAX 数据并行：每卡一个不同窗口，基座、适配器、力头与 Adam 状态复制；批次按首维切分，先对全局样本求损失再求梯度、裁剪、更新。不要将两张卡的剩余显存相加。设置 `--devices 2` 时必须只暴露两张 GPU；默认单设备保留原有随机采样方式。双卡 87 步遍历 174 个窗口一次，870 步对应 10 轮。起点是 π0.5 基座，不加载先前 CPU 冒烟测试的适配器。

在已配置好与 JAX 版本匹配的 CUDA 插件、动态库和 `ptxas` 的环境中，沿用上文的 `pi`、`trial`、`TMPDIR` 和 OpenPI 路径；改用新的输出目录 `fit`。以下卡号和比例仅为示例，启动前重新检查 `nvidia-smi`。关闭预占、限制 JAX 分配器不能保证整个进程显存上限或隔离算力。确认任务日志显示双卡图像分片、非零更新和安全余量。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,5 JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=.28
"$pi/.venv/bin/python" -u -m ego2skill.bimanual.train \
  --trial "$trial" --images "$trial/train_view/images.npz" \
  --checkpoint "$pi/checkpoints/pi05_base/params" --output "$fit" \
  --devices 2 --steps 870 --checkpoint-every 87
```

共享运行中，首次尝试 `dp2_01` 遇到可用显存变化，在更新前停止；`dp2_02` 使用按需分配，首次更新申请 10.45 GiB 临时缓冲失败。开发机 的 `dp2_03` 使用固定 28% 分配池，每卡约 26.6 GiB，实际进程显存约 27.8 GiB，加载前要求每卡至少 33,800 MiB 空闲。这个阈值是启动脚本的额外检查，训练入口本身不进行资源调度。

`progress.json` 记录最新断点步数。滚动文件 `training_state.msgpack` 含适配器、辅助头、Adam 状态和步数，保留配套 `history-<step>.json`。中断后确认旧进程已退出、基座和训练输入未变，再向同一命令加 `--resume`；从种子和步数复原窗口顺序与噪声序列。不要让两个进程写同一目录。`TMPDIR` 必须位于同一文件系统，训练完成后才可清理。最终 `trainable.msgpack` 仍为推理权重，不含优化器。双卡微调不能代替动作预检或独立闭环评测。

## 训练契约

原 32 维动作输入和输出扩至 54 维，新增权重从零开始。LoRA 覆盖视觉、语言、动作专家、调制、时间和动作投影；优化器只接收适配器和新增的法向力辅助头。冻结原始权重、嵌入、归一化参数及原偏置，并非全参数微调。

当前输入为单目图和包含 54 维当前关节状态的指令。目标为双臂位置增量、双手绝对关节指令及下一帧双手 12 个分区的模拟法向力。人手视觉触觉只作离线参考，不是牛顿力，也不作为推理必需输入。未将未来信息送入观测。窗口采样不等同于重放 1 kHz 控制；单段拟合不能验证泛化或真机安全。
