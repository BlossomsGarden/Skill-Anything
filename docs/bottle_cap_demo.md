# 双手拧开瓶盖的 100 条仿真示范

**第 07 批收录 1 条源视频参考动作和 99 条变化示范。** 左手稳瓶，右手旋拧、抬离、移盖并放到桌上，最后双手撤回。99 条变化中，51 条初抓达标，48 条因双指接触不足而在同一条轨迹内松开重抓。每条都通过 1 kHz 物理复播，并有同步的 30 Hz 头部、双腕、关节和十指触觉记录。

[重抓慢放与双指载荷](../figures/bottle_cap/enriched/regrasp.mp4) · [完整动作回放](../figures/bottle_cap/enriched/preview.mp4) · [逐条索引 CSV](../figures/bottle_cap/enriched/episodes.csv) · [录制清单及哈希](../figures/bottle_cap/enriched/manifest.json) · [Harness 复现命令](../reconstruction_pipeline/README.md#bottle-cap-host-execution)

![候选 18 从双手接近到稳瓶、旋盖、放盖和撤回的仿真关键帧](../figures/bottle_cap/enriched/keyframes.jpg)

**看候选 18 如何纠错。** 瓶位向远处偏移 30.394 mm，台面升高 70.338 mm。右手对盖总载荷一度达到 1.452 N，但拇指和食指同时达标仅持续 5 ms。控制器松开再捏，恢复稳定接触后以四段旋拧开盖，净空峰值 48.182 mm。全程仿真时间 23.111 秒。上图和视频使用仿真观察视角，三路原生相机帧存于 `candidate_0018.hdf5`。

## 初抓闭环怎样判定

控制器先随机保留接近开度的 11%–24.5%，再根据 MuJoCo 计算的右拇指、食指对盖法向力选择动作。候选 0 采用参考计划。以下时间均为变化示范的仿真毫秒，区间含起点、不含终点。[在线控制与独立复核](../src/ego2skill/sim/bottle_feedback.py)

| 检查窗 | 1 kHz 复播判据 | 候选 18 |
|---|---|---|
| 初抓 `[4450, 4490)` | `right_thumb_cap` 和 `right_index_cap` 各 ≥ 0.1 N，二者同时连续达标至少 30 ms 才走直接分支 | 最长 5 ms，触发重抓 |
| 松开 `[4720, 4770)` | 重抓分支的右手对盖总载荷 `right_cap` 连续低于 0.1 N 至少 30 ms | 50 ms |
| 起拧前最后 40 ms | 两指再次同时连续达标至少 30 ms。直接分支在 4730 ms 起拧，重抓分支在 5180 ms 起拧 | 40 ms |
| 起拧至首次净空为正 | 左手稳瓶且右手接触盖期间累计相对转角、全段净相对转角均须 ≥ 0.75 rad | 通过，首次脱离在 15261 ms |

48 条重抓的松开和重新对捏分别达到 50 ms 和 40 ms。按判定前 `right_cap` 峰值再分组，16 条达到过 0.1 N，9 条有载荷但低于 0.1 N，23 条载荷为零。CSV 用 `regrasp_after_contact` 标记第一组，后两组共用 `regrasp_after_miss`，可用 `initial_peak_n` 区分。**触发取决于两指同时达标的持续时间**，总载荷峰值仅用于事后分组。

核验时按 `candidate` 找到采集清单的 `accepted[].index`，比较 `trials[-1].feedback` 和 `trials[-1].pinch_audit`，再用 `audit.npz` 的 `contact_names` 定位 `contact_normal_force_n` 各列。原片中的换抓、计划内的旋拧换段和重置后的新尝试均排除在纠错计数之外。这里验证的是起拧前的接触不足，旋拧中途滑脱、掉盖恢复和真机闭环仍待评测。

<a id="coverage"></a>

## 动作多样性与困难补采

`collection_07` 使用 `seed=73`，共处理 277 个候选。`accepted` 收录 100 条，`reserve` 留存 5 条通过物理验收的备选，`rejected` 记录 172 条拒绝。下表只统计收录集。各项可以重叠，阈值来自 `pinch_recovery_v2`。[采样代码](../src/ego2skill/sim/bottle_enrichment.py) · [清单中的最低要求和实测计数](../figures/bottle_cap/enriched/manifest.json)

| 计数条件 | 最低要求 | 第 07 批 |
|---|---:|---:|
| 不同的最终动作计划 | 100 | 100 |
| 直接起拧 / 闭环重抓，仅计 99 条变化 | 25 / 25 | 51 / 48 |
| 4 / 5 / 6 段旋拧 | 10 / 20 / 10 | 37 / 32 / 31 |
| 近空，填充比例 < 10% | 12 | 14 |
| 远瓶，X 偏移 ≥ 22.5 mm | 18 | 29 |
| 高桌，台面升高 ≥ 60 mm | 18 | 28 |
| 同一条同时满足远瓶和高桌 | 6 | 9 |
| 瓶位与桌高的 16 个网格中最少的条数 | 2 | 3 |

**动作变化。** 四段旋拧的单段转角较大，六段较小。联合改变接近方向、左手稳瓶高度与挤压量、右手捏深与起转角、旋拧时长和放盖目标。收录集单段计划时长为 1.90–2.73 秒，计划转角为 1.56–2.30 rad。99 条变化示范的实际放盖点相对起始瓶位覆盖 X −94 至 −51 mm、Y −229 至 −184 mm。采集器还对物理场景和控制序列分别去重。[逐条执行与验收](../src/ego2skill/sim/bottle_rollouts.py)

**困难补采。** 每批根据已收录条目重算 `enrichment.missing`。远瓶高桌和近空按缺口的 4 倍分配采样目标，高桌、远瓶按缺口分配。从第二批起，欠采网格也按缺口的 4 倍加入目标池。提案要通过同一套物理和重抓复核，收录时还要给未满配额保留名额。

下表按 `cell_x_height` 展示收录数。行是瓶位 X 偏移，列是相对 930 mm 基准台面的升高，单位为 mm。区间含下界，最后一档也含上界。右下角的 9 条同时满足远瓶和高桌。

| X 偏移 ＼ 台面升高 | 0–20 | 20–40 | 40–60 | 60–80 |
|---|---:|---:|---:|---:|
| −45 至 −22.5 | 5 | 4 | 4 | 8 |
| −22.5 至 0 | 7 | 4 | 9 | 7 |
| 0 至 22.5 | 3 | 5 | 11 | 4 |
| 22.5 至 45 | 7 | 8 | 5 | **9** |

**覆盖边界。** 本批基于一套配对的瓶口和螺纹，独立变化瓶身高度、半径、瓶位、偏航、摩擦、台面及外观。按填充比例 10%、35%、65% 分档，依次收录 14、13、45、28 条。水按刚体载荷近似，随几何更新质量、质心和惯量。远瓶高桌补采偏向短瓶和适中载荷，9 条的高度倍率为 0.882–0.913、填充比例为 36.6%–74.9%。这些计数描述筛选后的覆盖范围，跨瓶型和跨螺纹的泛化能力需要单独评测。

## 参考动作与每条示范的起点

原片在第 176–184、240–248 帧可见右手调整抓握，第 280 帧已能看到盖子与瓶口分离。参考条 0 按同一操作顺序执行五段旋拧，最大净空 44.932 mm，随后持盖移动、放盖并撤回。只有这条完整轨迹通过验收，采集器才开始变化采样。[源视频阶段标注](../figures/bottle_cap/source/observed_phases.json) · [原片旋拧关键帧](../figures/bottle_cap/photo_reference/source_turns.jpg)

开头 12 帧右手缺检，因此采用第 516–530 帧双手都可见时的自然弯曲手型。双肘弯曲，两掌在胸前镜像伸出，起点与瓶盖、瓶身分离。候选 0 使用基准值，其余候选按集合种子和全局候选编号抽取一次 `ready_target`，通过 IK 得到本条 `scenario.ready_qpos_rad`。[手部跟踪摘要](../figures/bottle_cap/hand_anchor/summary.json) · [预备姿态采样和回位检查](../src/ego2skill/sim/bottle_ready.py)

| S2 仿真目标 | 参考条 | 变化范围 |
|---|---:|---:|
| 双掌前伸 X | 61 cm | ±2.5 cm |
| 双掌总间距 | 68 cm | ±3 cm |
| 双掌世界高度 Z | 117 cm | ±2.5 cm |
| 左右镜像偏航 | 各向外 25° | 幅度 ±6° |

首尾双掌镜像误差上限为 15 mm，头部画面预留 16 像素边距。放盖后恢复本条起点，末尾 200 ms 内每个关节相对首帧的最大绝对误差须 ≤ 0.025 rad。第 07 批共 100 个不同起始姿态，最大回位误差约 0.00778 rad。

![早期回位检查，左列为首帧，右列为末帧](../figures/bottle_cap/ready_randomized/paired_endpoints.png)

上图取自早期预备姿态检查的候选 0、1、4，用来说明首尾构图。历史固定姿态的左腕在部分稳瓶帧主要拍到背景，检查接触可见性时应同时查看三路画面。[首尾实测](../figures/bottle_cap/ready_randomized/paired_endpoints.json) · [历史三路回放](../figures/bottle_cap/framing/three_views.mp4) · [腕部取景抽查](../figures/bottle_cap/framing/wristcheck.jpg)

<a id="interface"></a>

## 30 Hz 录制怎样读取

`recordings_07` 的 4 个分片各含 25 条，共 **69,959 个动作区间，每个视角 70,059 帧**。每条在最后一个完整区间末尾多保留一帧。设 `N = duration_ms * 30 // 1000`，第 `i` 帧的标称时间为 `i / 30` 秒，对应物理步 `(1000 * i + 15) // 30`。例如参考条含 681 个动作区间，每路 682 帧。[采样时钟](../src/ego2skill/sim/bottle_sampling.py) · [HDF5 写入与校验](../src/ego2skill/sim/bottle_record.py)

| `s2_bottle_rgb30_v2` 字段 | 形状或长度 | 语义 |
|---|---|---|
| `time/seconds`、`time/next_seconds` | 各 `N` | 动作区间起止时刻，单位秒 |
| `time/frame_seconds`、`time/physics_ms` | 各 `N+1` | 标称观测时间与对应的 1 kHz 物理步 |
| `robot/qpos`、`robot/next_qpos` | 各 `[N, 58]` | 区间首尾实测关节角，按左臂、右臂、左手、右手排列 |
| `action/commanded` | `[N, 58]` | 帧起点的瞬时位置控制样本，单位 rad |
| `cameras/{camera}/rgb` | 每路 `N+1` | 320 × 256 JPEG，头部 `cam_stereo_left`、左腕 `cam_wrist_left`、右腕 `cam_wrist_right` |
| `robot/tactile/tacmap/{site}` | 每指 `[N+1, 240, 240]` | 十指仿真触觉图，`uint8` |
| `robot/contact_normal_n`、`robot/scalar_touch_n` | 各 `N+1` 行 | 法向力和标量触觉，按对应名称表取列，单位 N |

100 份 HDF5 的 `active_map_frames` 属性都记录了左右手拇指和食指的非零触觉帧，其余六指活跃帧数为零。变化条另有 `plan`、`feedback`、`pinch_audit` 三个 JSON 属性。重抓判定需要逐毫秒力值，30 Hz 采样不足以重建连续 30 ms 的接触。动力学复播使用 `trajectory.npz` 的 1 kHz 控制，逐帧保持 `action/commanded` 会改变控制时序。

## 从录制到独立训练集

采集清单和录制文件的 `training_ready=false` 表示这两个阶段只交付仿真证据与观测。TouchWAM 使用独立的瓶盖发布入口，任务名为 `unscrew_bottle_cap`，数据集类型为 `s2_bottle_joint72_30hz_v1`。[发布命令](../reconstruction_pipeline/README.md#release) · [发布校验](../src/ego2skill/touchwam/bottle_release.py) · [瓶盖读取器](../src/ego2skill/touchwam/bottle_dataset.py)

1. 发布程序重新计数收录集、动作计划、反馈分支和困难网格，核对 100 份录制与候选编号、场景、轨迹哈希和证据哈希的对应关系，并检查帧时钟和数据形状。
2. 以 `cell_x_height` 整格分配场景族，划出合计 **10 条** 的完整网格作为验证集，余下 **90 条** 用于训练。一个网格只进入一个集合，同一条的窗口也只属于该集合。
3. 每条内切出连续 32 步窗口。仅从训练窗口计算 58 维状态和 72 维动作的归一化参数，生成配套的 `joint72_stats.json` 与 `manifest.json`。加载时再核验来源、划分、统计和录制哈希。

窗口内所有步共用首帧关节角 `q0`。令 `u` 为每步的 `action/commanded`，`q1` 为对应的 `robot/next_qpos`。下面三段均以弧度表示。[动作编码](../src/ego2skill/touchwam/action_contract.py) · [窗口与通道映射](../src/ego2skill/touchwam/s2_dataset72.py)

| 72 维动作切片 | 编码 | 含义 |
|---|---|---|
| `0:14` | `q1[:14] - q0[:14]` | 双臂相对窗口首帧的实测角位移 |
| `14:58` | `u[14:58]` | 双手 44 个绝对关节指令 |
| `58:72` | `u[:14] - q1[:14]` | 双臂指令角与区间末实测角的残差 |

上述发布只定义 TouchWAM 的训练输入。100 条示范的物理验收结果衡量采集控制器，策略训练进度、独立闭环成功率和真机表现需另附对应证据。

## 引用资产与复核方法

| 侧面原图 | 仿真正面 | 直立原图 | 仿真斜俯视 |
|---|---|---|---|
| ![侧面照，用于估算瓶身比例和标签区域](../assets/demos/bottle_reference_side.jpg) | ![正面渲染，检查标签和瓶肩](../figures/bottle_cap/photo_reference/front.png) | ![直立照，用于估算提手宽度](../assets/demos/bottle_reference_upright.jpg) | ![斜俯视渲染，检查提手与独立瓶盖](../figures/bottle_cap/photo_reference/upright.png) |

| 来源 | 用途 |
|---|---|
| [静音发布版](../assets/demos/bottle_cap_source.mp4) · [抽帧总览](../figures/bottle_cap/source/contact_sheet.jpg) · [阶段标注](../figures/bottle_cap/source/observed_phases.json) | 531 帧、30 fps，按源帧记录动作顺序。视频 SHA-256 为 `8f37bd0b166486537f3a4392f37164fec4449083624f05414b510f074d8408d6` |
| [估算与文件哈希](../src/ego2skill/sim/assets/bottles/nongfu_1500/reference.json) | 农夫山泉 1.5 L 瓶。按直筒容量近似估算外高 34.1 cm、直径 8.5 cm，提手用刚性环近似 |
| [MuJoCo 场景](../src/ego2skill/sim/assets/bottles/nongfu_1500/scene.xml) | 同目录 `shell.obj`、`cap.obj`、`label.obj`、`label_source.png` 提供瓶身、独立瓶盖和标签。正面标签取自侧面照片，背面按可见颜色估计 |
| [HaWoR 手部估计](../figures/bottle_cap/hand_anchor/skeleton.mp4) · [手部 IK](../figures/bottle_cap/s2_hands/hand_replay.jpg) · [TouchAnything 预测](../figures/bottle_cap/touch_anchor/prediction.mp4) | 从同一视频提取离线手型先验。实物重量、开盖扭矩与真人指力无法从这些画面直接读出 |
| [第 07 批 CSV](../figures/bottle_cap/enriched/episodes.csv) · [第 07 批清单](../figures/bottle_cap/enriched/manifest.json) | 仓库内可直接复核候选、分支、物理参数、动作区间、帧数与哈希。完整回放需另备原始采集与录制目录 |

公开版移除了音轨和设备元数据。解码后的 531 帧与采集时的源片逐像素一致。两份视频的容器哈希不同，历史跟踪摘要记录采集时的哈希。复现时请对发布版重新生成跟踪和触觉缓存，并使用随附的阶段标注。

从仓库根目录运行以下只读示例，可用随附索引核对样本总数、分支、段数、困难场景和时钟计数。

```bash
python - <<'PY'
import csv
import json
from collections import Counter
from pathlib import Path

root = Path("figures/bottle_cap/enriched")
with (root / "episodes.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
episodes = manifest["episodes"]
assert len(rows) == len(episodes) == 100
assert len({row["candidate"] for row in rows}) == 100
for row, episode in zip(rows, episodes):
    assert int(row["candidate"]) == episode["candidate"]
    assert row["recording"] == episode["file"]
    assert int(row["duration_ms"]) * 30 // 1000 == episode["actions"]
    assert episode["frames_per_view"] == episode["actions"] + 1
counts = manifest["enrichment"]["counts"]
assert sum(row["branch"].startswith("regrasp_") for row in rows) == counts["recovered"]
assert sum(float(row["fill_pct"]) < 10 for row in rows) == counts["near_empty"]
assert sum(
    float(row["x_mm"]) >= 22.5 and float(row["table_rise_mm"]) >= 60
    for row in rows
) == counts["far_high"]
print(Counter(row["branch"] for row in rows))
print(Counter(row["strokes"] for row in rows))
print(sum(e["actions"] for e in episodes), sum(e["frames_per_view"] for e in episodes))
PY
```

持有原始数据时，用录制清单的 `collection_sha256` 核对 `collection_07/episodes/manifest.json`，用每条的 `source` 对照 `trajectory_sha256`，用 `sha256` 核对 `recordings_07` 中对应的 HDF5。按 `accepted[].directory` 查找 `trajectory.npz`、`audit.npz` 和 `audit.json`。100 份报告合计 **2,333,576 个物理步**，`replay_passed` 全部为真，`max_replay_qpos_error` 的最大值为 0。

早期试跑用于对照验收条件。单指接触、双指对捏和三段旋拧都曾出现接触或相对转动，但盖子仍在瓶口。它们展示了为什么还要检查净空、持盖、放置和撤手。[单指试跑](../figures/bottle_cap/photo_reference/pilot08/result.json) · [双指试跑](../figures/bottle_cap/photo_reference/pilot09/result.json) · [三段试跑](../figures/bottle_cap/photo_reference/pilot10/result.json)
