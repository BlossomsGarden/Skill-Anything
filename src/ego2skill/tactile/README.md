# 拧瓶盖时的接触信号

这段演示有三个可以对照的量。人的接触区域来自视频估计，机器人抓握判断读取仿真接触力，训练读取每个指尖的触觉图。

## 人手接触估计

![人手接触区域和相对强度](../../../figures/bottle_cap/enriched/contact.gif)

[瓶盖视觉触觉入口](../sim/bottle_touch_anything.py) 把同一段视频和 HaWoR 输出送入 [TouchAnything v2](https://github.com/PhanesAI/TouchAnything_v2)。使用获授权的 MANO 资产及匹配的 Epoch 17 权重，在对应环境设置 `TACTILE_CHECKPOINT`、`TACTILE_MANO_RIGHT_LBS` 和 `TACTILE_DINOV3_REPO`。

```bash
python -m ego2skill.sim.bottle_touch_anything \
  --video assets/demos/bottle_cap_source.mp4 --tracking "$TRACKS" \
  --repo "$TOUCHANYTHING_ROOT" --output "$RUN_ROOT/touch"
```

图中橙色表示接触概率达到 0.5，右侧为门控后的相对强度。两者均无量纲。[抓握先验](../sim/bottle_pipeline.py) 排除换抓时段，结合可见性与手部 IK 解选择有效帧。人手数据用于离线生成示范。

## 机器人双指载荷

![右手先松开再对捏，右侧显示解算的双指法向力](../../../figures/bottle_cap/enriched/correction.gif)

在 [独立复播](../sim/bottle_s2_audit.py) 的 `audit.npz` 中按 `contact_names` 查找 `right_thumb_cap`、`right_index_cap`，从 `contact_normal_force_n` 读取每毫秒的法向力。两指需同时达到 0.1 N 并连续保持 30 ms。这个判据依赖完整的 1 kHz 序列。

## 十指触觉图

![候选 259 的三路图像、接触载荷、关节指令与触觉图](../../../figures/bottle_cap/interface/sensors.gif)

[录制器](../sim/bottle_touch_record.py) 根据指尖传感器表面、法向和物体碰撞几何计算接触深度，量化、平滑后每指保存一张 240 × 240 的灰度图。100 条示范中，双侧拇指和食指均出现非零响应，其余六指保留零值。图中颜色反映灰度等级，力值另见 `robot/contact_normal_n`。

[录制键名和时间对齐](../../../docs/bottle_cap_demo.md#interface) · [触觉历史与未来监督](../touchwam/README.md) · [通用视觉处理](vision.py) · [通用教师窗口](samples.py)
