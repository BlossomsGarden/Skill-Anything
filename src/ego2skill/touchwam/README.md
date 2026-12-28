# 用拧瓶盖示范训练 TouchWAM

[采集与发布](../../../reconstruction_pipeline/README.md#release) · [HDF5 字段](../../../docs/bottle_cap_demo.md#interface) · [单条多模态回放](../../../figures/bottle_cap/interface/sensors.mp4)

从仓库根目录执行。准备外部 [TouchWAM 源码](https://github.com/PhanesAI/TouchWAM/tree/656804b0311ae61338c67769871243b446d37134)、配套 Python 环境和 TouchWAM-Pretrain 基座。把 `TOUCHWAM_ROOT`、`CKPT` 和 `RUN_ROOT` 设为绝对路径。下例沿用 Harness 的 `collection`、`recordings` 和 `release` 目录结构。

## 先检查训练输入

```bash
export PYTHONPATH="$PWD/src:$TOUCHWAM_ROOT:${PYTHONPATH:-}"
collection="$RUN_ROOT/collection"
release="$RUN_ROOT/release"
args=(--checkpoint "$CKPT" --task unscrew_bottle_cap
      --s2-72 --bottle-collection "$collection" --full-backbone
      --manifest "$release/manifest.json" --stats "$release/joint72_stats.json")
python -m ego2skill.touchwam "${args[@]}"
```

[数据发布器](bottle_release.py) 将整条轨迹按瓶位和桌高分组，同一格只属于一个集合。本次收录中，`cell_0_0` 与 `cell_2_1` 各有 5 条，合计 6,701 个验证窗口。其余 90 条提供 60,158 个训练窗口，覆盖 42 条重抓、47 条直接起拧和 1 条参考动作。动作与状态的分位数归一化仅使用训练集，超出归一化范围的值会被裁剪。

[窗口读取器](bottle_dataset.py) 沿用 30 Hz 时钟。每窗使用 9 帧多视角视频、4 帧触觉历史、8 帧未来触觉监督和 32 步动作。动作的 72 个有效通道映射到 80 个模型槽位，掩码区分有效通道和填充值。[动作契约](action_contract.py) 将双臂位移固定在同一个窗口起点，解码时加回起点和控制残差。

## 八卡微调

```bash
export ACCELERATE_DEEPSPEED_OFFLOAD_OPTIMIZER_DEVICE=none
export ACCELERATE_DEEPSPEED_OFFLOAD_PARAM_DEVICE=none
export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
torchrun --standalone --nproc-per-node=8 -m ego2skill.touchwam "${args[@]}" \
  --train --output "$RUN_ROOT/weights" --batch 24 --steps 9000 \
  --save-every 3000 --log-every 10 --workers 6 --prefetch 1 --recompute-layers 12
```

每卡 24 个窗口，全局 batch 为 192。使用 BF16、ZeRO-2 和前 12 层激活重算，每个 rank 配置 6 个加载进程，每进程预取 1 批。全主干 LoRA 使用动作 r16、触觉 r8、视频 r4。基座编码器与 VAE 冻结。[参数选择](adapters.py) · [运行时配置校验](__main__.py)

`weights` 下的时间戳目录包含 `config.yaml`、`training_data_contract.json`、`normalization_stats.json`、`training_metrics.jsonl` 和 `debug_loss_history.csv`。第 3,000、6,000、9,000 步保存可训练参数。推理时须配合同一基座和训练配置加载。

![拧瓶盖训练前 300 步，每十步一个记录点](../../../figures/bottle_cap/enriched/training.png)

## 评估留出的十条轨迹

指定已完成写入的模型快照。`TRAIN_RUN` 指向包含 `config.yaml` 的时间戳目录。使用独立的新输出目录，保留训练时的发布路径和录制文件。

```bash
python -m ego2skill.touchwam.evaluate_s2 \
  --run "$TRAIN_RUN" --adapter "$TRAIN_RUN/checkpoint_step_9000.safetensors" \
  --bottle-collection "$collection" --output "$RUN_ROOT/evaluation-9000" \
  --windows-per-episode 3 --denoise-steps 10 --seed 42 --device cuda:0
```

[评估器](evaluate_s2.py) 从每条轨迹的首、中、末段各取一个窗口。每次从录制观测独立预测后续 32 步。`report.json` 中 `action_errors` 分别统计臂部位移、手指指令和臂部控制残差的误差，`errors` 比较解码后的 58 轴指令与 `action/commanded`。单位为弧度。`chunks.npz` 保存逐窗预测、标签和锚点。判断开盖成功率还需要把策略动作反馈给仿真环境并重新观测。
