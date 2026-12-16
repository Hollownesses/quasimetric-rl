"""Plot already scored decision margins, including the same-cost controls."""
import os
import json
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/qrl_projected_mpl")
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm

ROOT = Path(__file__).resolve().parents[2] / 'results/qrl_power_paths_20261213'
BLUE, MUTED, HAIR, WRONG, RIGHT = '#152e45', '#536981', '#dae3ec', '#b04728', '#08776b'


def main():
    for font in ('/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(font).is_file():
            plt.rcParams['font.family'] = fm.FontProperties(fname=font).get_name()
            break
    plt.rcParams.update({'axes.unicode_minus':False, 'font.size':11, 'text.color':BLUE,
                         'axes.labelcolor':BLUE,'xtick.color':MUTED,'ytick.color':BLUE})
    data = json.loads((ROOT/'graphs/summary.json').read_text())
    fig, axes = plt.subplots(1,3,figsize=(13.5,4.65))
    fig.subplots_adjust(left=.089,right=.978,top=.69,bottom=.23,wspace=.26)
    fig.text(.026,.891,'幂次提高后，两组六节点图恢复了正确排序，长路径仍然反转', fontsize=18)
    fig.text(.026,.796,'首步决策分差  =  贵支路估计成本  −  便宜支路估计成本。正值选择便宜路线。',color=MUTED, fontsize=12)
    settings = [
        ('u_heavy','v_heavy','共享后缀  ·  1 组初值',(-.47,.93),[-.4,0,.4,.8]),
        ('rare','uniform','稀有边  ·  5 个种子',(-1.4,1.32),[-1,-.5,0,.5,1]),
        ('long',None,'256 状态长路径  ·  5 个种子',(-2.65,.4),[-2.5,-2,-1.5,-1,-.5,0])]
    for i, (ax, (k,ctrl,title,xlim,ticks)) in enumerate(zip(axes,settings)):
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlim(*xlim)
        ax.set_ylim(-.6,2.6)
        ax.set_xticks(ticks)
        ax.set_yticks([2,1,0],['原 QRL','对数 8 次幂','对数 32 次幂'] if i==0 else ['']*3)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',color=HAIR,lw=.8)
        ax.axvline(0,color='#718497',lw=1.3)
        ax.set_title(title,pad=9,color=BLUE,fontsize=13)
        for y,m in zip((2,1,0),('qrl','log8','log32')):
            row = data[k][m]
            gap = row['gap']
            color = RIGHT if gap>0 else WRONG
            if ctrl:
                g = data[ctrl][m]['gap']
                ax.plot([gap,g],[y,y],color='#b7c1cf',lw=1.7)
                ax.scatter(g,y,s=65,marker='o',facecolors='white',edgecolors=MUTED,linewidths=1.7,zorder=3)
            else:
                ax.hlines(y,row['min_gap'],row['max_gap'],color=color,lw=2.3)
                ax.vlines([row['min_gap'],row['max_gap']],y-.068,y+.068,color=color,lw=1.6)
            ax.scatter(gap,y,s=78,color=color,edgecolors='white',zorder=4)
            ax.annotate(f'{gap:+.3f}', (gap,y), xytext=(0,10), textcoords='offset points',
                        ha='center',color=color,fontsize=11.7)
    fig.text(.026,.073,'实点为训练末点均值。前两图的空心点分别表示查询集中在贵支路、边权均匀的对照。右图横线为种子范围。各图横轴刻度不同。',color=MUTED,fontsize=10.4)
    fig.savefig(ROOT/'margins.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
