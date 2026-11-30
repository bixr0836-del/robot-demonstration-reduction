# 一种机器人演示跨窗约减与操作特征提取方法

本项目处理同步采集的机械臂末端位置、姿态、力和力矩。原始轨迹按 16 帧分窗。程序计算每窗各档候选帧组的重建代价，再依据整轨预算分配各窗点数，以窗起点和窗内索引记录四类信号共用的保留帧，两者相加得到原始帧号。短尾原样保留。整轨可见时采用动态规划，逐窗采集时按剩余配额决策。

操作特征有两项用途。可选联合选帧用 32 维多尺度变化特征比较原窗与重建窗的操作分数。独立的 5 近邻识别评价在 32 维基础上比较平均状态、首尾变化及两组的组合，说明保留帧能够提供怎样的识别信息。[预算与指标](docs/ALLOCATION.md) · [特征定义](docs/FEATURES.md)

**直接查看原始数据**　打开 [原始数据CSV](原始数据CSV) 文件夹，双击 CSV 可用 Excel 查看 FMB 和 RH20T 的全部原始采样帧及实验所用字段。列名和文件说明见 [打开说明](原始数据CSV/打开说明.txt)。

## 主要结果

| 报告位置 | 对照条件 | 实测结果 |
| --- | --- | --- |
| 表 1，FMB | 平均每窗留 8 点，每条轨迹总帧数及窗内选帧规则相同 | 固定配额与跨窗分配的重建误差分别为 1.267 和 1.042，降低 17.7%。见 [FMB 汇总](results/fmb_allocation_summary.csv) |
| 表 1 附表，FMB | 固定跨窗物理选帧结果和 5 近邻规则，比较输入特征 | 从原 32 维到加入两组特征的 62 维，操作宏平均召回率由 44.67% 提高到 84.54%。见 [特征对照](results/fmb_directional_recall.csv) |
| 表 2，RH20T | 在 28 条轨迹上重复同预算对照，平均每窗留 8 点 | 固定配额与跨窗分配的重建误差分别为 0.824 和 0.583，降低 29.2%。见 [RH20T 汇总](results/rh20t_allocation_summary.csv) |

重建误差按整轨计算四通道归一化均方根误差，再对各轨迹等权平均。FMB 操作识别按物体形状留出，先在各轨迹内计算每类操作的召回率，再按轨迹和类别逐层等权平均。用于操作识别的标准化参数和逐窗决策的代价分布均由开发数据估计。[结果文件索引](results/README.md)

## 数据与文件

| 路径 | 内容 |
| --- | --- |
| [data](data/README.md) | FMB 和 RH20T 原始数值分片、数据版本和校验值、已整理的样例与特征表 |
| [docs](docs/ALLOCATION.md) | 整轨和逐窗分配说明、[RH20T 字段](docs/DATA.md)及[特征定义](docs/FEATURES.md) |
| [results](results/README.md) | 支撑报告的逐窗和逐轨迹明细、汇总与配对区间 |
| [scripts](scripts/trajectory_budget.py) | 计算、统计和绘图入口 |
| [src/reduction.py](src/reduction.py) | 共用的插值误差计算及四通道归一化尺度 |
| [tests](tests/test_trajectory_budget.py) | 插值误差、整轨预算和逐窗决策测试 |
| [figures](figures/README.md) | 图 1 至图 8、第 925 条演示附例及重绘说明 |

第 925 条演示的[逐帧样例](data/processed/fmb_allocation_example.csv)包括同步记录、联合选帧标记和重建值。报告图 2 附例读取样例里的原始受力列，并从[逐窗结果](results/fmb_allocation_windows.csv.gz)取得跨窗物理选帧的实际帧号。

## 安装与复现

在本 README 所在目录执行。实验使用 Python 3.14，依赖版本见 [requirements.txt](requirements.txt)。

**Linux 或 WSL**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

包内已包含各实验所需的原始数据和已计算结果。以下命令会重算并更新对应输出。Windows 下将下列命令开头的 `python` 换成 `.\.venv\Scripts\python.exe`。

```bash
python -m scripts.trajectory_budget
python -m scripts.allocation_pairs
python -m scripts.allocation_features
python -m scripts.directional_recall
python -m scripts.rh20t_allocation
```

FMB 主实验读取随包提供的通道消融、局部校正和最优参照明细以排除早期实验轨迹。逐窗策略复用主实验生成的样本清单，两种图表脚本可直接读取随包提供的结果。

| 用途 | 从项目根目录运行的命令，按行内顺序执行 |
| --- | --- |
| 实施例二、三的逐窗重放 | `python -m scripts.stream_budget`，`python -m scripts.unknown_horizon` |
| 实施例四的固定点数与辅助选帧 | `python -m scripts.task_preservation` |
| 实施例五的通道消融与固定点数参照 | `python -m scripts.fmb_study`，`python -m scripts.fmb_summary`，`python -m scripts.refinement_study`，`python -m scripts.plot_refinement`，`python -m scripts.optimality_study` |
| 实施例五的特征提取、维数选择与接触特征 | `python -m scripts.operation_features`，`python -m scripts.nested_features`，`python -m scripts.contact_features` |
| 重绘图 1、图 2 及第 925 条演示附例 | `python -m scripts.plot_allocation_evidence` |
| 重绘图 3 至图 8 | `python -m scripts.plot_course_figures` |

中文绘图需要微软雅黑、Noto Sans CJK SC 或黑体。需要重新获取数据时，运行 `python -m scripts.fetch_fmb` 或 `python -m scripts.download_pilot`。
