"""Render Chinese course-report figures 3 through 8 from the saved experiments."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import FancyBboxPatch, Polygon
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, ORANGE, PURPLE, GOLD = COLORS = ["#326899","#087C76","#C56A37","#705797","#AF842A"]
INK = "#193A49"
SKILLS = dict(go_to_board="移向板前",grasp="抓取",insert="插入",move_up="上移",
              place_on_fixture="放置到夹具",regrasp="重新抓取",rotate="旋转",macro_recall="宏平均")
NAMES = dict(uniform="等间隔",pose="仅位姿",all="四通道",wrench="仅受力",
             single="单尺度",multiscale="多尺度",nearby="邻近候选",physical="仅物理误差",
             joint="联合选点",fixed_joint="固定联合",adaptive_joint="整轨联合",
             mean_curve="均值预测",stochastic="随机规划",fixed="固定预算",unknown="未知时长",oracle="离线参照")


def setup():
    for path in (Path("/mnt/c/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/msyh.ttc")):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            bold = path.with_name("msyhbd.ttc")
            if bold.exists():
                font_manager.fontManager.addfont(str(bold))
    family = font_manager.findfont(font_manager.FontProperties(
        family=["Microsoft YaHei","Noto Sans CJK SC","SimHei"]),fallback_to_default=False)
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=family).get_name(),
        "font.size":12,"text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#9FB6BF",
        "xtick.color":INK,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,
        "axes.unicode_minus":False,"legend.frameon":False,"axes.axisbelow":True})


def read(name):
    return pd.read_csv(ROOT/"results"/(name+".csv"))


def save(fig,name):
    fig.savefig(ROOT/"figures"/(name+".png"),dpi=240,facecolor="white")
    plt.close(fig)


def bars(ax,table,xlabel,ylabel):
    table.rename(columns=NAMES).plot.bar(ax=ax,color=COLORS[:len(table.columns)],width=.77,rot=0)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis="y",alpha=.22)
    ax.legend(ncols=min(3,len(table.columns)),fontsize=10)


def chart():
    return plt.subplots(figsize=(7.1,4.6),layout="constrained")


def data_figures():
    fig,ax=chart()
    table=read("fmb_by_skill").query("fraction==0.35").pivot(index="skill",columns="mask",values="mean_episode_loss")
    bars(ax,table[[0,3,12,15,16]].rename(index=SKILLS,columns={0:"等间隔",3:"仅位姿",12:"仅受力",15:"四通道",16:"分窗四通道"}),"操作类别","平均归一化重建误差")
    save(fig,"fmb_skills")
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(7.1,4.3),layout="constrained")
    for ax,(shard,g) in zip(axes,read("fmb_refinement_summary").groupby("shard")):
        table=g.pivot(index="fraction",columns="method",values="loss")
        table["uniform"]=g.groupby("fraction").uniform.first()
        for j,col in enumerate(["uniform","nearby","single","multiscale"]):
            ax.plot(table.index*100,table[col],color=COLORS[j],marker="os^D"[j],label=NAMES[col])
        ax.set(title=f"分片 {shard:03d}",xlabel="保留点比例（%）",xticks=[20,35,50])
    axes[0].set_ylabel("平均归一化重建误差")
    axes[1].legend(fontsize=9)
    save(fig,"fmb_refinement")
    fig,ax=chart()
    table=read("fmb_operation_metrics").set_index("method").T.rename(index=SKILLS)*100
    bars(ax,table,"操作类别","轨迹等权召回率（%）")
    ax.set_ylim(0,128)
    ax.tick_params(axis="x",labelsize=9)
    save(fig,"fmb_operation_features")


def diagram(ax,title,steps,stage_names,output):
    ax.set(xlim=(0,10),ylim=(0,10))
    ax.axis("off")
    ax.text(.45,9.7,title,fontsize=17,weight="bold",va="center")
    n=len(steps)
    top,bottom=8.05,1.55
    ys=np.linspace(top,bottom,n)
    x=4.6
    def capsule(y,text):
        ax.text(x,y,text,ha="center",va="center",fontsize=11,color="white",
                bbox=dict(boxstyle="round,pad=.45,rounding_size=1",fc=TEAL,ec=TEAL))
    def arrow(y1,y2):
        ax.annotate("",xy=(x,y2),xytext=(x,y1),arrowprops=dict(arrowstyle="-|>",lw=1.4,color="#467582",shrinkA=0,shrinkB=0))
    capsule(9.0,"开始")
    arrow(8.73,top+.49)
    for i,((code,heading,sub,stage),y) in enumerate(zip(steps,ys)):
        color=[BLUE,TEAL,PURPLE][stage]
        bg=["#E6F0FA","#DEF4EE","#EFEAF7"][stage]
        left,right=.65,8.55
        if i==0:
            patch=Polygon([(left+.27,y+.46),(right,y+.46),(right-.27,y-.46),(left,y-.46)],closed=True)
        else:
            patch=FancyBboxPatch((left,y-.46),right-left,.92,boxstyle="round,pad=.012,rounding_size=.12")
        patch.set(facecolor=bg,edgecolor=color,linewidth=1.35)
        ax.add_patch(patch)
        ax.text(1.03,y,code,color=color,weight="bold",va="center",fontsize=11)
        ax.text(2.25,y+.16,heading,weight="bold",va="center",fontsize=12)
        ax.text(2.25,y-.19,sub,va="center",fontsize=9.5)
        if i==0 or stage!=steps[i-1][3]:
            ax.text(9.25,y,stage_names[stage],color=color,ha="center",va="center",fontsize=10,weight="bold")
            if i:
                middle=(ys[i-1]+y)/2
                for a,b in [(.52,4.34),(4.86,9.65)]:
                    ax.plot([a,b],[middle,middle],lw=.8,ls="--",color="#B5C9CC")
        if i+1<n:
            arrow(y-.47,ys[i+1]+.48)
    capsule(.48,output)
    arrow(bottom-.48,.76)


FLOWS = [
    ("fmb_task_preservation", "固定窗内的操作特征保持", ["提取", "评估", "选点"], "输出窗内保留索引", [
        ("S1", "提取原窗的操作特征", "每窗 16 帧，由 32 维特征计算操作分数", 0),
        ("S2", "重建同点数候选", "固定首尾，将一个内部点前移或后移一帧", 1),
        ("S4-1", "按重建误差筛选候选", "均方根误差不超过同档最小值的 1.10 倍", 1),
        ("S4-2", "按操作分数选取索引", "在通过筛选的候选中选取分数漂移最小者", 2),
    ]),
    ("fmb_stream_budget", "已知总帧数的逐窗预算决策", ["训练", "决策", "输出"], "提交当前窗索引并更新余额", [
        ("S3-2a", "估计未来窗口的代价分布", "从开发窗的五档代价曲线中选取 128 条代表曲线", 0),
        ("S3-2b", "计算不同余额的未来代价", "依照剩余窗数和可用点数递推期望代价", 0),
        ("S3-2c", "观察当前窗并选择档位", "在可行档位中最小化当前代价与未来代价之和", 1),
        ("S4", "选帧并扣减预算", "在选定档位内选取帧组，提交索引后处理下一窗", 2),
    ]),
    ("fmb_unknown_stop", "未知总帧数的逐窗选帧与结算", ["训练", "暂存", "结算"], "输出保留帧号并原样保留短尾", [
        ("S3-3a", "估计终止概率与余额价值", "由开发轨迹估计终止概率和结转点数的价值", 0),
        ("S3-3b", "暂存最近一个完整窗", "保留五档代价和候选索引，限定余额可在末窗结清", 1),
        ("S3-3c", "下一完整窗到达时提交前窗", "依据前窗代价和后继余额价值选档，按 S4 选帧", 2),
        ("S3-3d", "收到结束通知时结清", "将余额用于最后完整窗，按 S4 选帧并追加短尾", 2),
    ]),
]


def flow_figures():
    for name, title, stages, end, steps in FLOWS:
        fig, (ax, plot) = plt.subplots(
            2, 1, figsize=(7.3, 10), gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
        diagram(ax,title,steps,stages,end)
        if name == "fmb_task_preservation":
            d=read("fmb_task_preservation_summary")
            for j,(method,g) in enumerate(d.groupby("method")):
                plot.plot(g.kept,g.recall*100,marker="os^"[j],color=COLORS[j],label=NAMES[method])
            plot.axhline(d.raw_recall.iloc[0]*100,color=PURPLE,ls="--",label="完整原窗")
            plot.set(xlabel="每个完整窗保留点数",ylabel="操作宏召回率（%）",xticks=[4,6,8])
            plot.legend(fontsize=10,ncols=2)
        elif name == "fmb_stream_budget":
            d=read("fmb_stream_summary").query("metric=='rmse'").pivot(index="target",columns="method",values="value")
            bars(plot,d[["fixed_joint","mean_curve","stochastic","adaptive_joint"]],"每窗平均保留点数","整轨平均重建误差")
            plot.set_ylim(0,2.35)
        else:
            d=read("fmb_unknown_summary").query("metric=='rmse'").pivot(index=["scenario","target"],columns="method",values="value")
            d.index=[("自然结束" if s=="natural" else "提前截断")+f" · {k} 点" for s,k in d.index]
            bars(plot,d[["fixed","unknown","oracle"]],"停止方式与平均预算","整轨平均重建误差")
            plot.set_ylim(0,2.1)
        save(fig,name)


if __name__=="__main__":
    setup()
    data_figures()
    flow_figures()
