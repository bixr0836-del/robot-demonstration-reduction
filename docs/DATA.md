# RH20T 数值记录

同预算对照使用 RH20T 的 cfg1 配置，经 LeRobot 转换和 Voxel51 分片，共 28 条轨迹、9,564 帧。采样率为 10 Hz。按发布方数据卡，16 条轨迹采用 CC BY-SA 4.0，12 条采用 CC BY-NC 4.0。[子集数据卡](https://huggingface.co/datasets/Voxel51/rh20t-cfg1-28ep) · [RH20T 原项目](https://rh20t.github.io/) · [下载校验和](../data/manifests/pilot_sha256.json)

## 输入与整理

| 发布字段 | 处理方式 |
| --- | --- |
| `observation.state.ee_pose` | 前 3 列为末端位置，后 4 列为姿态四元数。按原分量顺序归一化，在共用索引间作球面插值。 |
| `observation.force` | 保留三轴力，在原字段坐标系中线性插值。 |
| `observation.torque` | 保留三轴力矩，按同一组索引和时间插值。 |

每条轨迹按原帧号排序，核对元数据中的帧数、帧号连续性、有限值、约 0.1 秒的采样间隔和四元数范数。转换数据未完整注明所有物理单位和坐标系，因此位置、力、力矩按发布单位记录；姿态误差用弧度表示。

## 输出

实验保存每条轨迹在两档预算、三种方法下的保留帧数和重建误差，以及报告表 2 的汇总结果。[逐轨迹结果](../results/rh20t_allocation_episodes.csv) · [汇总结果](../results/rh20t_allocation_summary.csv)
