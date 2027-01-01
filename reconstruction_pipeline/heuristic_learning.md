# 用失败轨迹学习 S2 开盖程序

从一次示范提取双手抓握与放松手型。模型只在开发阶段读失败轨迹、写条件规则。宿主用 MuJoCo 验证每次修改，按开发成绩冻结一个程序。执行阶段用深度、关节状态和指端载荷控制两臂与双手，跳过示范扩增、WAM / VLA 训练和模型推理。

本轮独立验收中，起始预设严格通过 11/18，学习候选通过 9/18。默认复查建议从 [firm 基线](../figures/bottle_cap/heuristic/firm.json) 开始。[学习候选](../figures/bottle_cap/heuristic/candidate.json) 和 [三轮提案](../figures/bottle_cap/heuristic/proposals.jsonl) 可用于复现实验。两份导出都需要与实验匹配的外部 S2 机器人 XML 和网格。直接复跑时，将下方 `--policy` 的参数换成对应的仓库内路径。

## 从演示进入 Harness

从仓库根目录运行。场景与视频缓存的准备见[宿主输入](README.md#选择场景与输入)。任务分析生成的 `host_execution.heuristic_learning` 给出宿主命令模板。下面以已有同源缓存和仓库内的标称瓶型为例。`RUN_ROOT` 是本次实验的独立目录，`HANDS` 指向包含 `summary.json` 和 `hand_replay.npz` 的缓存。没有手部 IK 缓存时可省略 `--hands`，由流水线计算。

```bash
export PYTHONPATH="$PWD/src"
scene=src/ego2skill/sim/assets/bottles/nongfu_1500/scene.xml
python -m ego2skill.sim.bottle_pipeline --heuristic --search \
  --robot-xml "$ROBOT_XML" --scene-xml "$scene" \
  --video "$VIDEO" --phases "$PHASES" --tracks "$TRACKS" \
  --hands "$HANDS" --touch "$TOUCH" \
  --seed 62413 --trials 6 --workers 4 --output "$RUN_ROOT/search"
```

搜索在相同的六个初态上评测四个预设，按严格通过、完整完成、脱盖、有效旋拧的计数依次比较。平局保留先出现的程序。`search/policy.json` 保存选中的预设、两组手型、开发种子和资产指纹。已有匹配的 v1 策略时可从下一条命令开始。

## 自动修改、筛选与冻结

使用项目的 DeepSeek Harness 时，将 `LLM_CONFIG` 指向[与运行网关匹配的配置](../config/llm.example.json)，认证沿用现有运行环境。每轮限一次无工具请求。模型只接收开发集摘要。宿主校验 JSON、生成控制量、积分并独立复播。

```bash
python -m ego2skill.heuristic.learning \
  --initial "$RUN_ROOT/search/policy.json" \
  --robot-xml "$ROBOT_XML" --scene-xml "$scene" \
  --llm-config "$LLM_CONFIG" --rounds 3 --trials 12 --workers 4 \
  --holdout-seed 736601 --holdout-trials 18 --output "$RUN_ROOT/learning"
```

也可以把 `--llm-config "$LLM_CONFIG"` 换成 `--stdio`，由宿主 Agent 通过 JSON Lines 连接。例如将进程放在远端、模型放在本机。每次读到一行 `{"prompt":"..."}`，将其中的文字交给模型，向子进程标准输入回写一行响应并刷新。读到 `complete` 后取最终结果。响应示例如下。

```json
{"hypothesis":"较高的瓶盖在后两段旋拧中失去双指接触，尝试下移接触点","candidates":[{"base":{},"rules":[{"feature":"cap_z_m","op":">","value":1.31,"set":{"pinch_depth":0.004,"min_grip":0.9}}]}]}
```

- 每轮至多三个完整候选。`base` 是相对起始预设的绝对参数覆盖，`rules` 按顺序匹配首帧测量，采用首个满足条件的 `set`。每个程序至多三条规则。位置、深度和半径用米，角度用弧度，时间用秒。[字段与边界](../src/ego2skill/heuristic/program.py)
- 每轮全部候选共用相同的开发初态。改变样本数时，分层采样器重新生成整组初态，因此学习开始时会重跑起始预设。定位失败、求解失败和任务失败都保留在分母里。严格按全体开发场景的成绩择优，相同分数保留原程序。全数严格通过时提前结束。
- 反馈中每个 `strokes` 元素表示一段正向旋拧的相对转角增量和至少两指接触瓶盖的时间占比。净空、指盖接触标签、独立复播结果只用于离线归因。[轨迹摘要](../src/ego2skill/heuristic/traces.py)
- 实时执行从模拟头部相机的理想深度拟合瓶盖位置、桌高和瓶身半径，在独立标称场景中求解接触 IK。起拧前 40 ms 内双指载荷同时达到 0.1 N 并连续保持 30 ms 才直接旋拧，否则重抓一次。每段正向旋拧以 100 Hz 采样载荷，最后一段开始前若已观测的双指有效比例低于 `min_grip` 则补拧一次。在线传感器汇总拇指、食指末节各自与所有物体的接触。[执行器](../src/ego2skill/heuristic/policy.py)
- 中断后用原命令加 `--resume`。可以调低 `--workers`。宿主核对运行约定、已保存提案和完整试验，再补齐缺项。SDK 已发出请求但缺少回答时，先查对应轮次的 `harness/`，恢复已取得的 `answer.json`。本轮回答不得包含指令、路径或评分逻辑。

## 独立验收与冻结复跑

冻结发生在抽取留出场景之前。新旧程序在同一组全新初态上一对一执行，各场只有一次连续仿真。若胜者仍为原程序，只执行一份。换模型或调整规则后，重新验收要换独立种子。

| 产物 | 检查方法 |
| --- | --- |
| `rounds/000/` | 查看基线的分数与轨迹 |
| `rounds/NNN/` | 对照 `request.json`、`answer.json`、`summary.json` 和逐场 `manifest.json`，追踪被拒提案、得失场景和胜者 |
| `policy.json` | 带 v1 预设、规则、手型、来源、实现指纹和开发成绩的 v2 导出 |
| `holdout/manifest.json` | 核对初态、触发规则、实际计划、关节与驱动限制、每场独立重积分误差 |
| `result.json` | `complete` 表示运行结束，`holdout.improved` 表示留出严格通过数增加。`gained` 和 `lost` 给出配对场景编号 |

单独运行冻结程序时，使用与导出匹配的机器人、标称场景、MuJoCo 和控制代码。复查同一组留出场景可沿用下面的种子及样本数。模型、视频和缓存均可离线。

```bash
python -m ego2skill.sim.bottle_pipeline --heuristic \
  --policy "$RUN_ROOT/learning/policy.json" \
  --robot-xml "$ROBOT_XML" --scene-xml "$scene" \
  --seed 736601 --trials 18 --workers 4 --output "$RUN_ROOT/replay"
```

`task_success` 要求稳瓶、旋拧、抬盖、持盖、落桌、撤手、瓶身稳定、回位、取景和重积分全部通过。`robot_demo_validated` 还要求关节、驱动及接触约束合格。[独立验收](../src/ego2skill/sim/bottle_s2_audit.py)

## 三轮开发记录

实验使用 S2 / Sharpa 固定基座 58 轴模型与 MuJoCo 3.13.0。先用开发种子 62413 在 6 个初态上选出 `firm`，再按相同种子抽取 12 个分层初态用于规则学习。Astra 通过 `--stdio` 读取每轮开发摘要，给出三套程序。共执行 12 个基线试验和 108 个候选试验。

| 截至该轮保留的程序 | 有效旋拧 | 脱盖 | 完整完成 | 严格通过 |
| --- | ---: | ---: | ---: | ---: |
| 起始预设 | 12 | 7 | 6 | 6 |
| 第一轮 | 12 | 9 | 7 | 7 |
| 第二轮 | 12 | 11 | 7 | 7 |
| 第三轮沿用第二轮 | 12 | 11 | 7 | 7 |

第 10 场从未脱盖变为严格通过。第 1、6、11 场已经脱盖，持盖搬运仍然失败。第 5 场的撤手距离不足。第 4 场没有脱盖。冻结规则按以下顺序判断。

1. 盖中心高于 1.338 m 时，左手提高支撑点，右手用四段较短的旋拧后提盖。
2. 否则，当盖中心前向坐标大于 0.640 m 时，右手下移夹持点，做五段旋拧并缩短放盖距离。
3. 否则，当盖中心低于 1.280 m 时，调整左手支撑高度和夹紧量，右手做六段旋拧。
4. 其余场景沿用起始预设。

要复查这次程序选择，可从匹配的起始预设出发，将学习命令中的 `--llm-config "$LLM_CONFIG"` 换成 `--stdio`，再在该命令末尾追加 `< figures/bottle_cap/heuristic/proposals.jsonl`，并指定新的输出目录。三行记录各对应一次已完成的模型提案。这条路径只重做仿真和选优。[提案记录](../figures/bottle_cap/heuristic/proposals.jsonl)

## 新初态上的配对结果

开发结束后，使用种子 736601 抽取 18 个独立场景。每对的初始物体状态、动力学参数和机器人准备姿态一致。两个程序都完成了 18 次有效旋拧，均有 12 次脱盖。开发和验收合计 156 条轨迹，逐条独立重积分，最大关节与物体位置状态向量误差为 0。

| 冻结程序 | 完整完成 | 严格通过 | 只在该程序通过的场次 |
| --- | ---: | ---: | --- |
| firm | 11/18 | 11/18 | 4、7、16 |
| 第二轮学习程序 | 10/18 | 9/18 | 1 |

第 1 场使用远距规则后成功脱盖并放稳。第 4 场动作完成但关节越限，第 7 场未脱盖，第 16 场脱盖后未能持续持盖。这三个退步场景的双指载荷有效率都超过 99%，单靠接触载荷持续时间难以判断盖子是否已经旋出、指间是否发生滑移。两套程序在这组留出场景都没有触发重抓或补拧。

学习候选的三条规则用紧凑 JSON 表示为 775 字节。含预设、手型、来源及校验信息的冻结文件为 8,475 字节。在 Giga-2506 的 CPU 上，对 12 个已拟合的开发场景调用 `Controller.select`，每组重复 10,000 遍，7 组耗时中位数折算为每次 1.84 微秒。该计时只覆盖首帧规则选择。深度拟合、接触 IK、1 kHz 控制与物理积分均另计。

仿真使用理想深度和模拟末节法向力。真实深度噪声、触觉标定、机载时延和实机开盖尚待验证。开发阶段的高并发仿真需要为每个进程预留模型、规划场景和审计轨迹的内存，按用户内存配额设置 `--workers`。

## 单手转球对照

单手实验单独使用 MuJoCo 4.0.1 与 22 轴左手，固定手腕，球预置在手中。运行 `python -m ego2skill.heuristic.ball --robot-xml "$BALL_ROBOT_XML" --output "$RUN_ROOT/ball"`，其中 XML 需要包含对应的 Sharpa 关节与执行器。按名义条件、三种开发扰动依次筛选周期波形，再对四种留出扰动逐一比较静止手型。

在 1.8 秒窗口内，四例都留住球，绕世界 X 轴的净转角为 0.066 至 0.119 rad。净角度与相对静止对照的增量都须达到 0.25 rad，同时满足留球和多指接触门槛，最终通过 0/4。第 302 例延长到 6 秒时净转角为 0.111 rad。持续掌内转球仍待解决。
