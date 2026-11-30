# 实验数据

原始数据是公开发布的真实机器人操作记录的低维数值分片。两套数值分片均已随包提供，程序读取末端位置、姿态、力和力矩，并使用帧号等字段对齐。

| 数据 | 在报告中的用途 | 版本或来源 |
| --- | --- | --- |
| FMB | 两个数值分片共 418,495 帧。整轨主实验从中抽取 600 条开发轨迹和 360 条测试轨迹 | [发布方数据卡](raw/fmb/README.md) · [版本和校验和](manifests/fmb.json) · [公开发布页](https://huggingface.co/datasets/robot-lev/fmb) |
| RH20T cfg1 | 28 条轨迹、9,564 帧，用于相同点数预算下的跨数据集重建验证 | [发布方数据卡及逐轨迹许可](raw/rh20t_pilot/README.md) · [校验和](manifests/pilot_sha256.json) · [公开发布页](https://huggingface.co/datasets/Voxel51/rh20t-cfg1-28ep) |

FMB 的两份逐帧分片是 `raw/fmb/file-000.parquet` 和 `file-001.parquet`，同目录还包含轨迹清单、数据格式描述及任务编号映射。RH20T 的逐帧数据位于 `raw/rh20t_pilot/data/chunk-000/`，相应轨迹长度及格式信息位于该数据集的 `meta/`。[RH20T 字段与单位](../docs/DATA.md)

## 随包提供的处理结果

| 文件 | 用途 |
| --- | --- |
| [`processed/fmb_allocation_example.csv`](processed/fmb_allocation_example.csv) | FMB 第 925 条轨迹的原值、重建值与保留帧标记 |
| [`processed/fmb_operation_features.csv`](processed/fmb_operation_features.csv) | 16 帧窗口的 32 维特征及操作标注，也是嵌套验证和接触特征实验的输入 |

