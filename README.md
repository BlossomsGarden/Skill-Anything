<p align="center">
  <img src="figures/bottle_cap/pipeline.png" width="100%" alt="Skill Anything：从一次人类示范出发，在 MuJoCo 重建、复播和扩增数据，训练供 Agent 调用的 WAM/VLA System 0 技能，下一步是真机验证">
</p>

<div align="center">

**一次人类示范，如何变成 Agent 能调用的双手技能？**

[仿真回放](#replay) · [重建与追踪](#reconstruction) · [闭环纠错](#feedback) · [数据接口](#interface) · [训练与验证](#policy) · [复现](#start) · [八条示范同屏](#gallery)

</div>

Skill Anything 的目标是让人示范一次，几个小时后，Agent 就能调用一项新的灵巧操作技能。以「帮我打开这瓶水」为例，Agent 负责选技能、判断何时完成。下层的 **System 0** 由针对任务训练的 WAM 或 VLA 担任，持续读取图像、关节和触觉，协调左手稳瓶、右手旋盖和放盖。

这里的 one-shot 指输入一段人类示范。Harness 在 MuJoCo 中重建交互、生成动作并验证物理结果，再用仿真数据训练策略。当前瓶盖案例已完成 **100 条示范的物理复播和同步录制**，TouchWAM 已启动训练。数小时端到端交付、Agent 调用和真机开盖仍是待验证的目标。

**启发式学习分支**也能直接从示范手型生成 S2 控制程序。离线模型根据失败轨迹修改抓握与旋拧规则，宿主在配对仿真中选择并冻结一个程序。执行时只需首帧深度、关节状态、指端载荷和接触 IK，可跳过 WAM / VLA 训练。[学习 Harness、冻结复跑与实验结果](reconstruction_pipeline/heuristic_learning.md)

<a id="replay"></a>
## 先看一次完整开盖

<p align="center">
  <a href="figures/bottle_cap/enriched/preview.mp4"><img src="figures/bottle_cap/enriched/replay.gif" width="900" alt="候选 18 的仿真复播。左手稳瓶，右手分四段拧盖，抬起并放在桌上，双手回到起点。右侧是瓶盖和瓶身特写"></a>
</p>

候选 **#018** 里，瓶子比基准远 30.4 mm，桌面高 70.3 mm。右手第一次没捏稳，松开重抓后分四段旋拧。右侧两个特写可以同时检查盖子有没有转动、瓶身有没有跟着转。动图加速展示了 23.111 秒的仿真过程。[完整回放](figures/bottle_cap/enriched/preview.mp4) · [关键帧](figures/bottle_cap/enriched/keyframes.jpg)

<a id="reconstruction"></a>
## 从第一视角还原接触过程

### 人在什么时候换抓？

![人类开瓶示范的十二帧时间线](figures/bottle_cap/source/contact_sheet.jpg)

17.7 秒的第一视角视频共 531 帧。第 176–184 帧和 240–248 帧能看到右手调整抓握，第 280 帧可以看到红盖离开瓶口。Harness 把这些阶段写进任务分析，提取稳定手型时跳过换抓区间。[静音视频](assets/demos/bottle_cap_source.mp4) · [阶段标注](figures/bottle_cap/source/observed_phases.json) · [任务分析](reconstruction_pipeline/task_analysis.py)

<a id="geometry"></a>
### 相机在动，瓶子动了多少？

![VGGT 的深度、单帧与多帧点云及相机轨迹。背景提供相机运动线索，移动双手在融合后产生重影](figures/bottle_cap/reconstruction_3x64/geometry.png)

VGGT 从 48 帧估计深度和相机轨迹。手和瓶盖会动，多帧点云中可见重影。我们用实物照片补充轮廓、瓶肩和提手，按约 1.5 L 的容量估算尺寸。最终采集使用照片拟合的瓶型，高约 34.1 cm，直径约 8.5 cm。[参考照片与尺度](docs/bottle_cap_demo.md#引用资产与复核方法) · [场景 XML](src/ego2skill/sim/assets/bottles/nongfu_1500/scene.xml)

| 提手与独立瓶盖 | MuJoCo 旋合状态 | 旋出后 |
|:---:|:---:|:---:|
| ![瓶颈细节](figures/bottle_cap/photo_reference/detail.png) | ![机构测试前](figures/bottle_cap/photo_reference/before.png) | ![机构测试后](figures/bottle_cap/photo_reference/after.png) |

瓶身和盖各有一个自由关节。独立机构测试覆盖静置、直拔、反拧和正拧抬升。前三种情况下盖子保持旋合，正拧抬升时盖子越过瓶口。通过这一步后，再把双手接入场景。[机构测试](src/ego2skill/sim/bottle_probe.py)

### 把人手姿态映射到机械手

![同一时刻的第一视角 RGB、HaWoR 与 MANO 关键点、左右 Sharpa 手的独立逆运动学解](figures/bottle_cap/hand_anchor/alignment.gif)

从左到右看原片、双手骨架和两只机械手的逆运动学解。青色代表左手，橙色代表右手。开头 12 帧右手缺检，右侧用 `INVALID` 标明。两手同时有跟踪结果的帧共 519 帧。[骨架视频](figures/bottle_cap/hand_anchor/skeleton.mp4) · [跟踪统计](figures/bottle_cap/hand_anchor/summary.json) · [手指重定向](src/ego2skill/sim/bottle_hand_replay.py)

![原片和 TouchAnything 对左右手接触区域与相对强度的逐帧预测](figures/bottle_cap/enriched/contact.gif)

TouchAnything 从画面估计接触区域和相对强度。经过可见性、动作阶段和 IK 有效性筛选，左手 135 帧、右手 125 帧参与抓握姿态加权。机器人重抓时使用的是 MuJoCo 解算的指尖法向力，单位为牛顿。[预测视频](figures/bottle_cap/touch_anchor/prediction.mp4) · [触觉来源与单位](src/ego2skill/tactile/README.md)

<a id="feedback"></a>
## 让机器人在同一次尝试里纠错

<p align="center">
  <a href="figures/bottle_cap/enriched/regrasp.mp4"><img src="figures/bottle_cap/enriched/correction.gif" width="800" alt="候选 18 的拇指与食指载荷、松开和重新捏住瓶盖的慢放"></a>
</p>

**捏一下就松了，怎么算抓稳？** 起拧前，控制器观察 40 ms。只有右拇指和食指同时达到 0.1 N，且连续维持至少 30 ms，才直接起拧。#018 初抓只维持 5 ms，控制器在当前状态松开、重新对捏，第二次维持了 40 ms。[纠错慢放](figures/bottle_cap/enriched/regrasp.mp4) · [反馈控制器](src/ego2skill/sim/bottle_feedback.py)

![候选 18 的四段相对转角和抬盖净空，瓶盖连续高于瓶口 1.897 秒](figures/bottle_cap/enriched/audit.png)

按 1 kHz 从初态重新执行控制序列。左图的四次爬升对应四段旋拧，右图中净空大于零的区间表示整个盖子越过瓶口。峰值为 **48.2 mm**。验收还会检查持盖移动、触桌放稳、双手撤回、关节限位与驱动饱和。[验收代码](src/ego2skill/sim/bottle_s2_audit.py) · [双臂与手指控制](src/ego2skill/bimanual/README.md)

<a id="interface"></a>
## 一条 episode 里有什么？

![候选 259 的头部及双腕视频、十指触觉图、右手载荷和三个关节指令，按同一时钟慢放](figures/bottle_cap/interface/sensors.gif)

#259 在起拧前的双指接触维持了 28 ms，距离门槛还差 2 ms，控制器随即重抓。画面下方的关节变化和载荷来自同一条录制。左腕有时主要拍到背景，可以结合头部和右腕视图检查接触。[原速与慢放](figures/bottle_cap/interface/sensors.mp4)

每条示范一个 HDF5 文件。设 `N` 为动作区间数，所有观测共享 **30 Hz** 时钟，末尾多保留一帧终态。

| 信号 | HDF5 键 | 形状与单位 |
|---|---|---|
| 头部、左腕、右腕 RGB | `cameras/{camera}/rgb` | 每路 `N+1` 帧，JPEG 解码后 320 × 256 |
| 当前和下一时刻关节角 | `robot/qpos`、`robot/next_qpos` | 各 `[N, 58]`，弧度 |
| 实际位置指令 | `action/commanded` | `[N, 58]`，在区间起点采样 1 kHz 控制量 |
| 十指触觉图 | `robot/tactile/tacmap/{site}` | 每指 `[N+1, 240, 240]`，uint8 |
| 接触法向力 | `robot/contact_normal_n` | `[N+1, 20]`，牛顿 |
| 时间对齐 | `time/frame_seconds`、`time/physics_ms` | 视频秒数与对应的仿真毫秒 |

训练时每窗 32 步，将 58 轴记录编码为 72 维动作，包含相对窗口起点的 14 维臂部位移、44 维手指指令和 14 维臂部控制残差。精确复播使用原始 1 kHz 控制序列。[数据接口与例子](docs/bottle_cap_demo.md#interface) · [编码与解码](src/ego2skill/touchwam/action_contract.py)

<a id="policy"></a>
## 从仿真数据到 System 0

TouchWAM 使用 90 条训练示范，另留出两个完整的瓶位与桌高组合，共 10 条。这样同一场景格的相邻窗口只进入一个集合。下图取自训练前 300 步，每 10 步记录一次。[训练配置与离线评估](src/ego2skill/touchwam/README.md)

![本轮 TouchWAM 的动作、触觉、视频训练损失，三图纵轴分别缩放](figures/bottle_cap/enriched/training.png)

**真机验证计划**　让 Agent 从「打开这瓶水」选择开盖技能，System 0 根据连续观测控制双手，执行后把瓶盖是否分离、瓶身是否稳定、盖子是否放稳交回 Agent 判断。评测将分别记录技能选择、执行成功率和失败后的处理。下方回放展示采集控制器生成的示范，策略的留出集误差、闭环表现和真机结果待测。

<a id="start"></a>
## 复现入口

在可用 OpenGL 或已配置 EGL / OSMesa 的 Linux、Python 3.11 环境中，先对随仓库提供的瓶型做机构测试。`RUN_ROOT` 指向新的实验目录。

```bash
python -m pip install -e '.[harness]'
export RUN_ROOT="$PWD/../bottle-run"
python -m ego2skill.sim.bottle_probe \
  --scene src/ego2skill/sim/assets/bottles/nongfu_1500/scene.xml \
  --output "$RUN_ROOT/asset_probe"
```

完整流程还需要外部的 VGGT、HaWoR、MANO、TouchAnything、S2 / Sharpa 机器人与传感器资产，以及 TouchWAM 基座。仓库提供代码、场景、演示、逐条索引和文件哈希。完整 HDF5 和模型权重由实验环境管理。

[重建与采集 Harness](reconstruction_pipeline/README.md) · [数据录制](reconstruction_pipeline/README.md#recording) · [训练集发布](reconstruction_pipeline/README.md#release) · [示范核验](docs/bottle_cap_demo.md) · [上游与许可](NOTICE) · [Apache 2.0](LICENSE)

<a id="gallery"></a>
## 100 条示范如何覆盖不同的动作和环境？

Harness 检查了 277 个候选，收录 100 条，另留 5 条备选。**1 条参考动作、51 条直接起拧、48 条闭环重抓。** 这 100 条共包含 69,959 个动作区间。

![每个点对应一条已验收示范，左图展示瓶位与桌高，右图展示单段转角与时长，颜色区分直接、重抓与参考动作](figures/bottle_cap/enriched/coverage.png)

- **域随机化**　联动改变瓶位、朝向、瓶身高径、填充质量、摩擦、桌高、纹理和预备姿态。水量用刚体质量、质心和惯量近似。
- **动作多样化**　改变接近方向、稳瓶高度、对捏深度、起转角、节奏和放盖点。四段、五段、六段旋拧分别有 37、32、31 条。
- **困难区域补采**　根据已验收样本的缺口调整下一批提案。16 个场景格每格至少 3 条，左图右上角的远瓶高桌组合有 9 条。

### 八条轨迹同屏

**上排直接起拧，下排松开重抓。** 从左到右分别是四、五、六、四段旋拧。为便于对照，同屏视频按离盖、触桌和回位时刻分段对齐。每格来自独立的头部相机录制。

[![八条真实仿真录制的两行四列同步回放，上排 050、172、011、200，下排 215、151、259、018](figures/bottle_cap/gallery/grid.gif)](figures/bottle_cap/gallery/grid.mp4)

[高清 2 × 4 回放](figures/bottle_cap/gallery/grid.mp4) · [逐条参数 CSV](figures/bottle_cap/enriched/episodes.csv) · [录制清单](figures/bottle_cap/enriched/manifest.json) · [采样规则与实测分布](docs/bottle_cap_demo.md#coverage)
