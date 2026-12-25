# 从双手视频生成仿真监督

已在 开发机 运行的 `stand_touch_01` 从同一段收支架视频导出 189 个观测、188 次转移。这里的“教师”指通过复验的**浮动双腕**和 Sharpa 双手控制序列；它不是一台有完整机械臂的机器人。当前没有针对该任务训练的 π0.5 权重。

## 两条标签来源

- 人手：原始 RGB → 原 HaWoR 逐帧左右手网格 → [TouchAnything-v2](https://github.com/PhanesAI/TouchAnything_v2) Epoch 17。每手 404 个掌侧顶点，输出接触概率和无单位强度。使用相机坐标计算裁剪区域，局部顶点减质心；左手由官方预测器镜像一次。双手均 189 帧有效、无模板、无裁剪回退。8 帧双向窗口用到了未来画面，只可作离线目标。跟踪有效不等于所有顶点可见。
- 机器人：原始控制量 → MuJoCo 3.13 完整重放，按手与支架之间每个接触对计算支架施加给手的作用力，排除自碰、桌面和重复子树。法向量标量相加，三维力和接触力矩转到世界轴，力矩参考点平移至当时的实测仿真腕原点。不是传感器读数，不含完整机械臂的惯性、重力或驱动力。
- 借鉴 [TouchWAM](https://arxiv.org/abs/2612.09653) 的分区和来源隔离思路。这里只采用左右手各六区，不是其 67 区编码器、24 槽协议或训练权重。按官方掩码 region_id 1、2、3、4、5、0 对应拇指、食指、中指、无名指、小指、掌；机器人按接触连杆分区，包含非掌侧接触。只共享时间和区域索引，**不把人手强度换算为牛顿**。

## 复跑

开发机从独立仓库根目录运行。要求原始审核与跟踪目录可读；使用用户已授权的 MANO，权重和第三方代码单独存放。不要分发 MANO、密钥或模型。用 [官方模型卡](https://huggingface.co/PHANES-AI/TouchAnything-v2) 的 SHA-256 核对权重。实际使用以下目录和版本，重新部署时需要在 deps 放置相应提交的代码。DINOv3 只需本地模型定义，不另下载骨干权重。视觉端用 HaWoR 环境的 PyTorch、OpenCV、safetensors，动力学端使用 sim 环境。CPU 运行，不调用 DeepSeek。

```bash
set -eo pipefail
umask 077
source scripts/giga.sh
project="$D2S_PROJECT"
export TMPDIR="$project/tmp/touch-$(date +%s)-$$"
mkdir "$TMPDIR"
out="$project/runs/touch-$(date +%s)-$$"
ep="$project/runs/stand_live_05/episodes/000"
ta="$project/deps/touchanything-df72af180f2c7cf8a61e1273722d618abe92dac3"
export TACTILE_DINOV3_REPO="$project/deps/dinov3-6876159a11b4df116f30f667f8c9888617df0751"
export TACTILE_CHECKPOINT="$project/checkpoints/TouchAnything-v2/tactile_epoch17_weights.safetensors"
export TACTILE_MANO_RIGHT_LBS="$project/cache/touch/MANO_RIGHT_lbs.npz"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "3a4bd8e1e0ebb9ea478f20045d16b20a6c9514533ed79041bf4e099227b1317c  $TACTILE_CHECKPOINT" | sha256sum -c -
if [ ! -f "$TACTILE_MANO_RIGHT_LBS" ]; then
  "$HAWOR_NATIVE_PYTHON" "$ta/scripts/prepare_mano.py" \
    --mano-pkl "$HAWOR_NATIVE_ROOT/_DATA/data/mano/MANO_RIGHT.pkl" --output "$TACTILE_MANO_RIGHT_LBS"
fi
"$HAWOR_NATIVE_PYTHON" -m ego2skill.tactile.vision --episode "$ep" --repo "$ta" --output "$out/human"
python -m ego2skill.tactile --teacher "$project/runs/stand_ik_02_reassessed" \
  --human "$out/human" --masks "$ta/assets/masks/palmar404_masks.npz" --output "$out/dataset"
rmdir "$TMPDIR"
```

第二条入口可直接复用已有 `human`，输出必须为新目录。只有写出 `manifest.json` 并通过哈希校验才视为完整样本。必须保留原仿真 trial，复验目录只引用它。仅支持本例的连续固定时钟、无画面校正变换、直接检测与全长跟踪。

## 读数与时序

- `human/prediction.mp4` 从左至右是输入、概率 ≥ 0.5 的预测接触、相对强度。`human/predictions.npz` 保留官方逐顶点输出及有效掩码，未覆盖的顶点可为 NaN。
- `dataset/episode.npz`：`human_rgb` 和 `sim_rgb` 为 224×224 RGB uint8 等比填边，`human_nodes_camera_m` 为相机系 21 点。分区的 `human_max_probability` 和 `human_max_gated_intensity` 分别对画内顶点取最大值，不能把最大值当作校准的区域概率。无覆盖处的零必须由 `human_region_valid` 屏蔽。`human_in_frame_fraction` 不判断遮挡。
- `frames` 依照原渲染映射取状态。`state_time_s` 比视频 `time_s` 晚 0–0.667 ms。动作对应**下一帧到达前最后一个**原生控制步，非当前即时控制。每侧 28 维 = 相对本帧仿真腕的世界平移差 (m)、世界旋转向量 (rad)、22 个手指绝对目标 (rad)。绝对位姿采用 xyz + wxyz。动作段中的每一步都有自己的起点，不能当作整段相对首帧。30 Hz 下采样控制不能代替 1 kHz 闭环验证。
- `dataset/contacts.npz`：6,268 个原生状态的法向载荷、三维合力及腕矩。取样到视频时钟后为 `sim_normal_n`、`sim_force_world_n`、`sim_wrist_moment_world_nm`；`sim_next_impulse_ns`、`sim_next_peak_n` 为下一帧间隔内法向冲量及峰值，严格只作目标。
- `dataset/metrics.json`：单物体直接法向载荷最大差 0 N；力、力矩的平衡残差分别小于 7e-15 N、2e-15 Nm，仅验证数值一致性。用仿真阈值 0.01 N 和视觉阈值 0.5 作描述性比较：左中指仿真接触 60 帧均有视觉响应，但人手食指有 93 帧视觉响应而仿真为 0。不是测量准确率，不应强制逐指对应。

```python
from pathlib import Path
from ego2skill.tactile.samples import TeacherChunks

dataset = TeacherChunks(Path("dataset"), horizon=15)
sample = dataset[0]
print(len(dataset), sample["targets"]["action"].shape)
```

共 174 个重叠窗口，不是 174 条独立示范。观测取当前仿真状态和同一状态的渲染图，源相机是离线标定轨迹，非实机在线相机。未来视频、视觉触觉和下一帧指令不进观测。按整段示范划分训练/验证；只有一段时最多验证拟合和闭环复现，不能报告泛化率。

## 双臂迁移与训练计划（未执行）

1. 确定双臂型号、法兰安装、主动关节和零位。Bench2Dex 双 iiwa7 + Sharpa 有 58 个运动关节，默认仅 54 个主动。每侧 thumb_MCP_AA 和 pinky_CMC 在重定向配置中锁零，本例右拇指该目标为 -0.300 rad。不能直接截取当前动作或把锁零后的轨迹沿用为成功样本。
2. 取得匹配网格，转为 MuJoCo 模型，按名称和轴向注册关节。以当前腕轨迹、右轨持续支撑和折叠目标重解双臂 IK，检查限位、速度、自碰及环境碰撞。以完整关节驱动重跑仿真和验收，重新采集动作/力觉。当前导出器主动拒绝非浮腕模型，需要新双臂映射。
3. π0.5 原生投影为 32 维。建议按目标主动维度适配动作输入/输出投影，先检查权重加载差异，再对单目 RGB、指令、当前本体状态和动作做小规模 LoRA 训练。以未来仿真接触、载荷和腕矩为辅助监督，人手视觉接触仅作独立弱标签。没有相应传感器时不要把仿真真值作为部署必需输入。
4. 分别核验基座恢复、有效梯度、参数更新、保存重载、开环误差和 MuJoCo 闭环原版四项验收；再扩展多初态和独立示范。没有真机型号及安全审查前不发控制指令。
