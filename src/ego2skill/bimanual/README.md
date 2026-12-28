# 双手开盖的动作控制

瓶盖示范使用固定基座的 S2 和两只 Sharpa 手。左手握住瓶身，右手旋拧、提盖、移到桌面并释放。每只手有 22 个指关节，双臂各有 7 个关节。瓶盖任务的控制器和验收程序集中在 [sim](../sim)，训练示例见 [TouchWAM](../touchwam/README.md)。

![从接近到回位的双手动作](../../../figures/bottle_cap/enriched/replay.gif)

## 从手指姿态到双臂动作

1. [手指重定向](../sim/bottle_hand_replay.py) 按每只手的关节方向拟合 22 维手型，保存有效性和相机系手腕位姿。用原片最后半秒中双手均可靠的观察估计放松手型。
2. [初始姿态](../sim/bottle_ready.py) 采样双手前伸距离、间距、高度和腕部朝向，检查关节范围、取景和初始接触。结束时回到本条示范的初态。
3. [接触 IK](../sim/bottle_contact_ik.py) 以瓶身和盖子的几何为目标求解双臂和手指。通过分段旋拧保持可达，换段时调整右手姿态。每次改变瓶位或尺寸都重新求解。
4. [接触反馈](../sim/bottle_feedback.py) 用双指对盖载荷判断初抓，必要时在同一物理状态中松开重抓。
5. [复播验收](../sim/bottle_s2_audit.py) 从初态再次执行原控制序列，检查瓶身稳定、旋拧、脱盖、持盖、放置和撤手，同时核对每一步的状态误差。

[双手录制和训练接口](../../../docs/bottle_cap_demo.md#interface) 按左臂、右臂、左手、右手排列关节。`robot/qpos` 是测量值，`action/commanded` 是控制指令，二者均为 58 维。动作编码与恢复见 [encode72 和 decode72](../touchwam/action_contract.py)。

## 本目录的接口

这里还保留独立的双臂开发模块。[场景构建](scene.py)、[逆运动学](ik.py)、[复播](rollout.py) 和 [渲染](render.py) 使用各自的机器人布局与场景契约。[S2 读取器](s2_data.py)、[输入适配](s2_input.py) 和 [训练](s2_train.py) 面向单独验收的 OpenPI 数据。使用本页的瓶盖录制时，请遵循 [30 Hz 采集、录制和发布流程](../../../reconstruction_pipeline/README.md#bottle-cap-host-execution)。
