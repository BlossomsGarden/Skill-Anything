# 从开瓶视频到双手仿真示范

DeepSeek Harness 从第一视角视频和两张照片提取任务约束，重建瓶身、瓶盖和相机，交付可独立检查的 MuJoCo 场景。宿主程序再运行 S2 双手控制器，先验收一条完整动作，再采集变化示范、录制三路图像和触觉。训练集由单独的发布程序生成。

[瓶盖实测与逐条核验](../docs/bottle_cap_demo.md) · [宿主采集](#bottle-cap-host-execution) · [30 Hz 录制](#recording) · [训练集发布](#release)

## 准备瓶盖重建

以下命令均从仓库根目录执行。将 `RUN_ROOT` 设为仓库外本次运行的独立目录，后续各阶段用不同的新子目录。先用 [3 轮瓶盖配置](../config/llm.bottle-3x64.json) 检查输入。它按顺序读取[直立照](../assets/demos/bottle_reference_upright.jpg)和[侧面照](../assets/demos/bottle_reference_side.jpg)，并从仓库内的 [bottles](../src/ego2skill/sim/assets/bottles) 复制支持的场景、网格和纹理。

```bash
video=assets/demos/bottle_cap_source.mp4
: "${RUN_ROOT:?请设置仓库外的独立运行目录}"
python scripts/reconstruct.py \
  --video "$video" --config config/llm.bottle-3x64.json \
  --handoff --prepare-only --output "$RUN_ROOT/prepare"
```

`--prepare-only` 解码视频、准备输入与隔离工作区，停在任务分析之前。检查 `protocol.json`、`workspace/source/` 和 `status.json`。正式运行时去掉 `--prepare-only` 并换用新的输出目录，例如 `"$RUN_ROOT/reconstruction"`。仅需分析时改用 `--analysis-only`，新分析会调用一次模型，随后停在建模之前。

- 运行环境需提供 Harness SDK、Blender、MuJoCo 与 VGGT。可用 `DEMO2SKILL_DSH_PYTHON`、`DEMO2SKILL_BLENDER_BIN`、`DEMO2SKILL_MUJOCO4_PYTHON`（或 `EGO2SKILL_MUJOCO4_PYTHON`）、`DEMO2SKILL_VGGT_PYTHON`、`DEMO2SKILL_VGGT_ROOT` 和 `DEMO2SKILL_VGGT_CHECKPOINT` 指定各自位置。模型与请求预算见配置，认证由运行环境提供。样例使用路由别名 `dsv41ultra`，按实际网关设置 `deepseek.model`。如使用 SSH 桥接，需将本地 `D2S_BRIDGE_MODEL` 设为同一路由。
- 本配置要求 VGGT。新分析占用 1 次请求，随后三轮建模上限依次为 63、64、64 次，总计最多 192 次。复用分析时每轮上限为 64 次。[单轮配置](../config/llm.bottle-core.json) 的预算是分析 1 次、建模最多 95 次。若采用仓库内的参考资产，可给单轮配置显式传入 `--reference-assets src/ego2skill/sim/assets/bottles`。
- `--reuse-evidence "$previous"` 从旧运行根目录读取任务分析和 VGGT 证据，核对视频哈希、帧数、帧率、照片顺序和哈希、任务目标及旧分析副本。`--reuse-visual "$previous"` 单独复制同一视频的既有建模成果。两者可组合，输出始终写入新的运行目录。

## Harness 交付什么

[任务分析](task_analysis.py) 根据按时间排序的源帧和照片，记录左右手角色、动作阶段、可见接触、成功条件、失败反例和未知量。瓶盖计划需要七个 `bottle_factor`，分别为瓶位 `placement`、填充质量 `fill_mass`、瓶盖配对几何 `bottle_cap_variant`、台面高度 `support_height`、颜色 `support_color`、摩擦 `support_friction` 和预备姿态 `ready_pose`。规划时提出的变化范围要经过后续仿真验证。

确认是开盖任务后，Harness 把 `host_execution` 写入运行根和 `workspace/` 下的 `task_analysis.json`，并写入 `workspace/TASK.txt`。仅在复用经核验的旧分析、恰有原六个轴且尚无 `host_execution` 时，才在新计划中补入来源为 `host_legacy_upgrade` 的 `ready_pose`。新分析缺轴会被拒绝。

[重建入口](run.py) 先核对 `workspace/evidence/vggt/` 的源视频、首尾采样帧、相机记录和预测，再启动建模。稀疏几何的尺度和方向需标定，拍摄抖动由相机轨迹解释。用下面的文件逐项检查交付。

| 检查项 | 运行目录下的证据 | 验收重点 |
|---|---|---|
| 外形与取景 | `workspace/` 中的 `scene.blend`、`scene.glb`、`camera.json`、`grounding.json`、`report.txt` 和 `preview/{first.png,comparison.jpg,off_axis.png}` | 首帧对齐、异视角几何、尺度来源与相机参数 |
| 语义和时间 | `workspace/general_scene.json`、`workspace/camera_track.json` | `--handoff` 交付可动部件和覆盖源视频全部帧的相机轨迹 |
| 开盖机构 | `workspace/behavior_plan.md`、`workspace/simulation/{scene.xml,checks.json}`、`rounds.json`、`physics_gate/` | 瓶身和盖为独立被动自由体。静置、直拔和反拧时保持旋合，正向旋拧抬升后盖子完全越过瓶口 |

每轮的问题记录在 `rounds.json`。检查最终状态和对应场景的独立探针报告。逐轮探针写到 `physics_rounds/round_XX/`，最终独立复测写到 `physics_gate/physics.json`。

重建实现可从[瓶盖建模提示](prompt_bottle_3x64.txt)、[语义交接约定](handoff_prompt.txt)、[VGGT 导出](tools/vggt_video.py)、[点云查询](tools/grounding.py)和[技能检索](../src/ego2skill/reconstruction/skill_library.py)追溯。若置信度过滤后点云为空，[恢复工具](tools/recover_vggt_export.py)可用已保存的预测重新导出。

## Bottle-cap host execution

若目标是直接执行控制程序，宿主可选择 `host_execution.heuristic_learning`。它使用同源视频先验进行配对搜索、离线程序修改、冻结与独立验收。[启发式学习 Harness](heuristic_learning.md)

`host_execution.auto_run=false`。宿主接手前核对场景交付、独立机构探针和同源输入。可在仓库根目录直接打印当前执行模板，查看 `argv`、验收阶段与覆盖要求。

```bash
PYTHONPATH=src python - <<'PY'
import json
from reconstruction_pipeline.task_analysis import bottle_host_execution

print(json.dumps(bottle_host_execution(), ensure_ascii=False, indent=2))
PY
```

### 选择场景与输入

以下命令使用第 07 批实际采用的 [1.5 L 照片拟合资产](../src/ego2skill/sim/assets/bottles/nongfu_1500/reference.json)。复核新重建时，将 `scene` 指向该次的 `workspace/simulation/scene.xml`，`video` 指向对应的 `workspace/source/video.mp4`，后续所有阶段使用同一套场景资产。更换瓶口或螺纹副时重新验收。

```bash
video=assets/demos/bottle_cap_source.mp4
: "${RUN_ROOT:?请设置仓库外的独立运行目录}"
scene=src/ego2skill/sim/assets/bottles/nongfu_1500/scene.xml
phases=figures/bottle_cap/source/observed_phases.json
collection="$RUN_ROOT/collection"
recordings="$RUN_ROOT/recordings"
PYTHONPATH=src python -m ego2skill.sim.bottle_probe \
  --scene "$scene" --output "$RUN_ROOT/asset_probe"
```

先查看 `asset_probe/physics.json` 的 `physics_passed`。该探针对机构直接施加载荷，`robot_demo_validated=false`。机器人验收从下一步的候选 0 开始。

| 外部输入 | 内容与来源 |
|---|---|
| `ROBOT_XML` | 固定基座 S2 / Sharpa 的 58 驱动 XML 及配套网格 |
| `TRACKS` | 与原视频逐帧对应的 HaWoR `hand_tracks.npz`，供手部 IK 和 TouchAnything 共用 |
| `TOUCH` | 同一跟踪结果生成的 TouchAnything 目录，含 `source.json`、`regions.npz`、`predictions.npz` |
| `SENSOR_DIR` | 录制指尖图所需的 Sharpa `tactileSensor_map_*.npy` 点位和法向映射 |

[阶段标注](../figures/bottle_cap/source/observed_phases.json) 用 `source_sha256` 绑定视频。`cap_grasp_and_unscrewing` 中的 `seconds` 和 `regrasp_frame_intervals` 用于选择稳定抓握帧，排除原片中途换抓。离线预测为手型提供权重，在线重抓读取 MuJoCo 解算的指盖接触力。

### 先复播参考条，再生成变化条

```bash
PYTHONPATH=src python -m ego2skill.sim.bottle_pipeline \
  --enriched --seed 73 --max-batches 16 \
  --video "$video" --scene-xml "$scene" --robot-xml "$ROBOT_XML" \
  --phases "$phases" --tracks "$TRACKS" --touch "$TOUCH" \
  --output "$collection"
```

[采集入口](../src/ego2skill/sim/bottle_pipeline.py) 默认从跟踪结果求手部 IK。如已有同源缓存，可加 `--hands "$HANDS"` 指向含 `summary.json` 和 `hand_replay.npz` 的目录，程序会检查跟踪、机器人和回放哈希。第 07 批使用 MuJoCo 3.13.0，种子为 73。

1. **完整动作。** 参考条 0 先通过稳瓶、旋拧、抬离、持盖移动、放盖、撤手、瓶身稳定、回位和头部取景检查。逐条核验 IK、碰撞、关节与控制限位、载荷和饱和，按 1 kHz 复播。每条只采一次镜像预备姿态，末尾回到本条首帧的 58 维关节角。
2. **闭环重抓。** 99 条变化示范在起拧前观察右拇指和食指。40 ms 内两指各自 ≥ 0.1 N 的重叠时间需连续达到 30 ms，否则在同一条内松开、重捏。用 `trials[-1].feedback`、`pinch_audit` 和 `audit.npz` 复核判定、松开、重新接触和随后双手协作旋转。重置重试、计划内换段和原片换抓单独处理。[反馈与复播](../src/ego2skill/sim/bottle_feedback.py)
3. **多样化与困难补采。** 以 `accepted` 的最终动作计划去重，联合改变接近、稳瓶、对捏、旋拧段数与幅度、节奏和落点。每批用 `enrichment.missing` 计算缺口，增加远瓶高桌、近空、高桌、远瓶和欠采网格的提案，给尚未达标的类别保留名额。按同一条的瓶位和桌高判断联合条件。[采样与配额](../src/ego2skill/sim/bottle_enrichment.py) · [各项下限与实测](../docs/bottle_cap_demo.md#coverage)

检查 `$collection/episodes/manifest.json` 的 `schema=bottle_s2_episodes_v2`、`complete=true`、`enrichment.contract.version=pinch_recovery_v2`、`enrichment.passed=true`、`enrichment.missing={}` 和 `enrichment.unique_plans=100`。逐条查看 `audit.json` 的 `robot_demo_validated` 与 `replay_passed`。

若中断且原清单已写出，确认原进程已停止，以相同命令追加 `--resume`。续跑会核验种子、输入、MuJoCo 版本、`ready_distribution`、增强规则和已收录前缀。若缺口仍在，查看 `rejected`、`reserve` 和 `enrichment.counts`，按实际通过数报告。

<a id="recording"></a>

## 30 Hz 同步录制

在采集时使用的 MuJoCo 环境中，以相同机器人和场景录制。下面的单分片命令输出逐条 HDF5 和 `shard_0_of_1.json`。

```bash
PYTHONPATH=src python -m ego2skill.sim.bottle_record \
  --episodes "$collection/episodes" --scene-xml "$scene" \
  --robot-xml "$ROBOT_XML" --sensor-dir "$SENSOR_DIR" \
  --output "$recordings"
```

[录制程序](../src/ego2skill/sim/bottle_record.py) 按收录顺序分片。复现四分片时，给上面的命令分别加 `--shards 4 --shard 0` 至 `--shards 4 --shard 3`，共用同一新录制目录，每个分片执行一次。第 07 批每片 25 条，[汇总清单](../figures/bottle_cap/enriched/manifest.json) 另行按收录顺序整理。

每条 `s2_bottle_rgb30_v2` 含 `N` 个动作区间和 `N+1` 帧三路 RGB 与十指触觉。`action/commanded` 取区间起点的瞬时控制值。复查 30 ms 触发条件或重演动力学时，读取原始 1 kHz 证据。[字段、时钟与动作编码](../docs/bottle_cap_demo.md#interface)

<a id="release"></a>

## 独立发布 TouchWAM 训练集

采集和录制保留 `training_ready=false`。在已配置外部 TouchWAM 源码与依赖的环境中，令 `TOUCHWAM_ROOT` 指向该源码根目录。使用包含恰好 100 个对应 HDF5 的录制目录，将发布结果写入新目录。

```bash
release="$RUN_ROOT/release"
PYTHONPATH="src:$TOUCHWAM_ROOT" python -m ego2skill.touchwam.bottle_release \
  --collection "$collection" --recordings "$recordings" --output "$release"
```

[发布程序](../src/ego2skill/touchwam/bottle_release.py) 复算增强指标，核对场景、轨迹、证据哈希和录制时钟，按瓶位 X 与台面升高的完整网格划分 **90 条训练、10 条验证**。仅用训练窗口计算归一化参数。输出 `manifest.json` 和 `joint72_stats.json` 后执行 `verify_release`。发布清单按录制文件的实际位置索引，迁移录制目录后需重新发布。

[TouchWAM 入口](../src/ego2skill/touchwam/__main__.py) 通过 `--s2-72`、`--bottle-collection "$collection"`、`--task unscrew_bottle_cap`、`--manifest "$release/manifest.json"` 和 `--stats "$release/joint72_stats.json"` 关联同一次发布并重新核验。[训练和留出集评估](../src/ego2skill/touchwam/README.md) 展示了命令和指标。策略的闭环开盖成功率需由独立评测给出。
