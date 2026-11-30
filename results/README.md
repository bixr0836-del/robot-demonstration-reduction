# 实验结果

CSV 保留计算精度，报告中的数值按显示位数取整。`.csv.gz` 是 gzip 压缩的 CSV。汇总表适合比较方法，逐窗表则可用轨迹编号和窗首帧号定位一次具体选择。

## RH20T

| 文件 | 用途 |
| --- | --- |
| [rh20t_allocation_summary.csv](rh20t_allocation_summary.csv) | 报告表 2。两档点数下的三方法平均误差、整轨保留率和配对区间。 |
| [rh20t_allocation_episodes.csv](rh20t_allocation_episodes.csv) | 三种选帧方法的逐轨迹重建误差与保留帧数。 |

## 通道消融与局部校正

| 文件 | 用途 |
| --- | --- |
| [fmb_ablation.csv](fmb_ablation.csv) | FMB 早期 200 条轨迹各预算与通道组合的损失。 |
| [fmb_by_skill.csv](fmb_by_skill.csv) | 按操作类别汇总各特征方案的重建损失，对应图 6。 |
| [fmb_holdout.csv](fmb_holdout.csv) | 按形状留出后的逐轨迹选点比较。 |
| [fmb_summary.csv](fmb_summary.csv) | 按形状等权汇总的多档预算消融结果。 |
| [fmb_refinement.csv](fmb_refinement.csv) | 两分片逐轨迹记录局部校正前后的损失。 |
| [fmb_refinement_summary.csv](fmb_refinement_summary.csv) | 按分片、预算和校正方法汇总结果，对应图 7。 |
| [fmb_refinement_intervals.csv](fmb_refinement_intervals.csv) | 多尺度候选相对三种参照的轨迹配对区间。 |
| [fmb_optimality.csv](fmb_optimality.csv) | 短轨迹最优重建误差、校正误差及求解耗时明细。 |
| [fmb_optimality_summary.csv](fmb_optimality_summary.csv) | 按分片和预算汇总的最优误差差距与耗时。 |

## 窗口识别与特征选择

| 文件 | 用途 |
| --- | --- |
| [fmb_operation_metrics.csv](fmb_operation_metrics.csv) | 各操作及宏平均召回率，对应图 8。 |
| [fmb_operation_coverage.csv](fmb_operation_coverage.csv) | 每分片各操作所覆盖的窗口数与轨迹数。 |
| [fmb_nested_selection.csv](fmb_nested_selection.csv) | 嵌套验证每折选出的维数、正则系数和特征列。 |
| [fmb_nested_summary.csv](fmb_nested_summary.csv) | 维数约束下的宏召回及去除稀有类后的结果。 |
| [fmb_nested_stability.csv](fmb_nested_stability.csv) | 限制最多 16 维时各特征入选的折数。 |
| [fmb_nested_interval.csv](fmb_nested_interval.csv) | 16 维相对完整特征的召回差异区间（排除稀有类）。 |

## 同点数选帧

| 文件 | 用途 |
| --- | --- |
| [fmb_task_preservation_summary.csv](fmb_task_preservation_summary.csv) | 按点数与选点方法汇总误差及识别效果，对应图 5。 |
| [fmb_task_preservation_intervals.csv](fmb_task_preservation_intervals.csv) | 联合与仅物理选点的宏召回差值区间。 |

## 整轨预算

| 文件 | 用途 |
| --- | --- |
| [fmb_allocation_cohort.csv](fmb_allocation_cohort.csv) | 整轨实验的两分片样本清单，列出轨迹编号、形状与帧数。 |
| [fmb_allocation_windows.csv.gz](fmb_allocation_windows.csv.gz) | 整轨实验的逐窗索引、误差、标签和两个分类器预测。 |
| [fmb_allocation_pairs.csv](fmb_allocation_pairs.csv) | 两档预算的逐轨迹配对统计。 |
| [fmb_directional_recall.csv](fmb_directional_recall.csv) | 不同特征组合的独立识别结果，对应表 1 附表。 |
| [fmb_allocation_summary.csv](fmb_allocation_summary.csv) | 整轨主结果，对应表 1 与图 2。 |

## 逐窗分配

| 文件 | 用途 |
| --- | --- |
| [fmb_stream_summary.csv](fmb_stream_summary.csv) | 定长逐窗策略与固定、离线策略的对照，对应图 3。 |
| [fmb_stream_intervals.csv](fmb_stream_intervals.csv) | 逐窗随机策略相对各参照的配对差值区间。 |
| [fmb_unknown_summary.csv](fmb_unknown_summary.csv) | 自然结束与提前截断下的误差和召回率，对应图 4。 |
| [fmb_unknown_intervals.csv](fmb_unknown_intervals.csv) | 未知时长策略相对固定预算的轨迹配对区间。 |

接触特征实验的 [fmb_contact_ablation.csv](fmb_contact_ablation.csv) 列出三种输入组合在各形状和整个外部测试集上的宏平均召回率。逐窗特征、预测及预算明细可由对应实验脚本重新生成。
