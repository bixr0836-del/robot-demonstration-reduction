"""Rebuild the main flow, allocation comparison and episode 925 panels."""
import numpy as np
from scripts.plot_course_figures import ROOT, plt, pd, setup, diagram, read, save


def main():
    setup()
    fig, ax = plt.subplots(figsize=(7.3, 6), layout='constrained')
    diagram(ax, '同步演示轨迹的跨窗选帧', [
        ('S1', '同步分窗', '核对四类信号，划分连续的 16 帧窗口', 0),
        ('S2', '建立每窗五档代价表', '对候选帧插值，计算四通道归一化重建误差', 0),
        ('S3', '按总预算分配各窗点数', '整轨可见时动态规划并回溯，逐窗到达时预留预算', 1),
        ('S4', '选择帧号并合并', '取所选档位的最低误差候选，转为全局帧号并追加尾帧', 2)
    ], ['输入', '预算', '输出'], '四通道共用的原始帧索引')
    save(fig, 'allocation_main_flow')
    fig, ax = plt.subplots(figsize=(7, 4.1), layout='constrained')
    table = read('fmb_allocation_summary').pivot(index='target', columns='method', values='rmse')
    table[['uniform','fixed_physical','adaptive_physical']].set_axis(
        ['等间隔','固定点数、物理选帧','跨窗分配、物理选帧'], axis=1).plot.bar(ax=ax, rot=0)
    ax.set(xlabel='平均每个完整窗保留点数', ylabel='整轨平均归一化重建误差', ylim=(0,2.25))
    ax.legend(fontsize=10)
    save(fig, 'allocation_main_comparison')
    data = pd.read_csv(ROOT/'data/processed/fmb_allocation_example.csv').set_index('frame')
    records = pd.read_csv(ROOT/'results/fmb_allocation_windows.csv.gz').query(
        "episode==925 and target==8 and method=='adaptive_physical'").set_index('start')
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.65), layout='constrained')
    for ax, start in zip(axes, [16, 48]):
        kept = start + np.fromstring(records.loc[start,'indices'], sep=' ', dtype=int)
        z = data.loc[start:start+15,'original_fz']
        ax.plot(z.index,z,color='#303940',label='原值')
        ax.plot(kept,z.loc[kept],'o--',ms=3,color='#087c76',label='保留点及重建')
        ax.set(title=f'第 {start}–{start+15} 帧，保留 {len(kept)} 点',xlabel='原始帧号')
    axes[0].set_ylabel('末端 z 轴力（发布单位）')
    axes[1].legend(fontsize=8)
    save(fig, 'allocation_925_physical')


if __name__ == '__main__':
    main()
