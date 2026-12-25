<div align="center">

# 🦾 Skill Anything

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)

**看一遍人类收起电脑支架，机器人能学到什么？**

🎥 1 段视频　→　👐 50 条仿真示范　→　🧠 π0.5 全模块 LoRA

<img src="figures/arms.gif" width="560" alt="双臂机器人在 MuJoCo 中稳定支架并折叠支臂">

**MuJoCo 教师轨迹回放** · 不是策略自主执行或真机演示

[🖐️ 手部跟踪](#hands) · [🌡️ 触觉](#touch) · [🎲 示范生成](#data) · [🏋️ 策略训练](#train) · [🚀 快速开始](#start)

</div>

![收支架的三个阶段：稳住、收窄、折叠](figures/fold.svg)

<a id="hands"></a>
## 🖐️ 从第一视角到两只灵巧手

[🎬 查看上游输入视频](https://github.com/OrangeRangeAngeNge/Demo2Skill/blob/08643e8231b6bc85db600afa535d0ca34abff163/assets/demos/stand_source.mp4) · 6.3 秒 · 189 帧 · 每只手 21 个关键点

![HaWoR 与 MANO 双手关键点的归一化相机投影，青色左手、橙色右手](figures/tracking.svg)

| 👐 纯手版 · 浮腕回放 | 🎯 接触约束 IK · 浮腕教师 |
|:---:|:---:|
| ![纯手中间结果](figures/hands.gif) | ![接触约束求解后的示范](figures/ik.gif) |
| 观察手指姿态和接近方向 | 检查接触、支撑与折叠顺序 |

<a id="touch"></a>
## 🌡️ 哪根手指先碰到支架？

**👁️ 从视频估计** · TouchAnything v2，左图为接触判定，右图为相对强度。

<p align="center"><img src="figures/touch.gif" width="640" alt="双手接触区域和相对强度随时间变化"></p>

**🧲 从仿真计算** · 每手五指加手掌，共 12 路法向力。

![示范 16 的双手分区法向力汇总，按 125 毫秒取均值](figures/force.svg)

> 右手先稳住支架，左手再折叠支臂。两条曲线刻度不同；视觉强度不是牛顿值，仿真力也不是真人实测力。

<a id="data"></a>
## 🎲 一段视频，怎么变成 50 条示范？

![92 条候选中 35 条物理淘汰，50 条入选，7 条备用](figures/selection.svg)

| 阶段 | 做什么 |
|---|---|
| 🧠 [DeepSeek Harness](src/ego2skill/bimanual/design.py) | 设计双肘角度、左手接近距离与方向的采样范围 |
| 🦾 [双臂 IK](src/ego2skill/bimanual/campaign.py) | 每条重新求解，固定物体初态与手指目标 |
| 🧱 [MuJoCo 回放](src/ego2skill/bimanual/rollout.py) | 检查关节限位、支撑连续性、任务目标和复播一致性 |
| 🔎 [逐条复核](src/ego2skill/bimanual/selection.py) | 对照视频和仿真证据，去重后发布训练清单 |

**50 条不同的机器人轨迹**，不是 50 次真人采集，也不是 50 种抓法。

<a id="train"></a>
## 🏋️ π0.5 看到什么、预测什么？

| 👀 训练视角 | 🧩 监督信号 |
|:---:|:---|
| ![224×224 机器人训练视角](figures/rgb.gif) | **输入**　RGB + 54 维关节状态 + 指令<br><br>**双臂**　14 维逐步关节增量<br>**双手**　40 维绝对关节角<br>**力头**　12 路仿真法向力<br><br>**时序**　30 Hz · 每窗 15 步 · 不跨轨迹 |

**8,700 个窗口** · 8 卡 × 16 · 10,000 步目标 · 每 2,000 步保留独立权重

![当前实验前 2000 步总损失，每 50 步均值从 0.868 降到 0.399](figures/loss.svg)

📉 图中仅展示前 2,000 步。**训练损失不等于任务成功率**；动作预检、独立闭环和真机验证仍须分别通过。

<a id="start"></a>
## 🚀 快速开始

```bash
# Linux · Python 3.11
python -m pip install -e '.[harness]'
python -m ego2skill.pipeline --help
```

| 想做什么？ | 入口 |
|---|---|
| 🛠️ 配置环境 | [环境脚本](scripts/giga.sh) · [模型配置](config/llm.example.json) |
| 🖐️ 提取触觉 | [视觉接触与仿真载荷](src/ego2skill/tactile/README.md) |
| 🤖 生成双臂示范 | [场景、IK、回放与验收](src/ego2skill/bimanual/README.md) |
| ⚡ 调用训练 | [Harness 入口](src/ego2skill/bimanual/harness50.sh) · [LoRA](src/ego2skill/bimanual/train.py) · [动作预检](src/ego2skill/bimanual/preflight.py) |

<details>
<summary>☁️ 已发布 50 条示范？展开查看训练入口</summary>

在共享项目的 `runs/` 下准备含 `manifest.json` 和 `selection.json` 的目录。设置 `D2S_PROJECT`、`D2S_SSH_HOST`、`D2S_SSH_HOSTS` 和本机模型网关。

```bash
# 只校验：会请求一次 DeepSeek，不会启动 GPU 训练
bash src/ego2skill/bimanual/harness50.sh my_campaign new_fit
```

已有云端 worker 时，配置 `D2S_JOB_ID`、`D2S_WORKER`、`D2S_TRAIN_UID` 和 `D2S_NVIDIA_LIBS`，确认资源与权限后追加 `--launch`。启动不等于训练成功，请检查日志中的分片、步数和损失。

</details>

## 🙌 致谢与依赖

基于 [Demo2Skill](https://github.com/OrangeRangeAngeNge/Demo2Skill/tree/08643e8231b6bc85db600afa535d0ca34abff163) 的研究扩展。完整运行另需 Bubblewrap、HaWoR、MANO、Blender、MuJoCo 和 OpenPI。

📐 手部尺度校准需自行提供 `assets/human_hand_reference.json`（MANO 的 10 个 `betas`、正数 `scale` 和 `units: meters`）。缺少先验时，尺度检查返回未验证。

🔒 不附带原始视频、账号凭证、真人手形标定、机器人资产、训练数据或模型权重。请从各项目按授权获取。

## 📜 许可证

本项目采用 [Apache License 2.0](LICENSE) 发布。上游来源与主要改动见 [NOTICE](NOTICE)。仓库外的第三方模型、数据和资产遵循各自的许可条款。
