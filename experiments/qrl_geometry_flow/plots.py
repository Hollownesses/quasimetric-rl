"""Evaluation-only plots from saved scores."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/qrl_projected_mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from .shared import *

def config():
    for f in ('/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(f).is_file():
            plt.rcParams['font.family']=font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10.8,'text.color':'#162b44',
        'xtick.color':'#415a72','ytick.color':'#415a72','axes.labelcolor':'#314960'})
def clean(ax):
    for s in ax.spines.values():s.set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    ax.grid(axis='x',color='#d7e0e9',lw=.6)
def task4():
    a=np.load(OUT/'decomposition.npz')
    m=a['origin']
    sel=(a['ids']//50==3)&(m<-.01)
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.55),gridspec_kw={'width_ratios':[1,1.08]})
    fig.subplots_adjust(left=.074,right=.98,top=.755,bottom=.19,wspace=.42)
    fig.text(.045,.917,'同一批绕墙分支，教师与距离网络向相反方向移动',size=18)
    fig.text(.045,.847,'任务 4    /    18 个不同初态，跨三个种子共 51 次初始错误    /    正值表示更偏向参考动作',color='#405974')
    ax=axs[0]
    clean(ax)
    ax.set_title('相对初始分差的变化',loc='left',fontsize=13,pad=13)
    x=-m[sel]
    for k,col,label,marker in [('wide3_checked','#127965','距离网络末步','o'),('target3','#b14b2b','长程教师目标','^')]:
        ax.scatter(x,a[k][sel]-m[sel],label=label,c=col,s=31,marker=marker,alpha=.82,edgecolor='white',lw=.4)
    ax.axhline(0,color='#708a9a',lw=.8)
    ax.set(xlabel='初始分差缺口（步）',ylabel='分差变化（步）',xlim=(0,3.25),ylim=(-.52,.55))
    ax.legend(loc='lower right',frameon=False,ncol=2,handletextpad=.1,columnspacing=.65,fontsize=9.5)
    ax=axs[1]
    clean(ax)
    ax.set_title('原训练轨迹上的累计贡献',loc='left',fontsize=13,pad=13)
    groups=['absolute','edge','pair','projection']
    for i in range(3):
        v=read(folder(i)/'effects.json')['means']
        ax.barh(np.arange(4)+(i-1)*.215,np.array(v)[[1,0,2,4]],height=.19,color=['#17687a','#c48a33','#675aa6'][i],label='种子 '+str(i))
    ax.set(yticks=np.arange(4),yticklabels=['绝对回归','边约束','差分回归','投影修正'],ylim=(3.85,-.55),xlim=(-.75,.75),xlabel='对分差的平均贡献（步）')
    ax.axvline(0,color='#395269',lw=.8)
    ax.legend(ncol=3,frameon=False,loc='lower center',fontsize=9.5)
    fig.text(.045,.037,'左图按同一后继对比较，右图在已发生的参数轨迹上分摊每步效应。各项被单独重新训练时可能改变符号。',fontsize=10,color='#465e73')
    fig.savefig(OUT/'task4.png',dpi=160)
    plt.close(fig)
def benchmark():
    earlier=read(OUT/'bootstrap.json')
    more=read(OUT/'fresh.json')
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.55))
    fig.subplots_adjust(left=.12,right=.965,top=.72,bottom=.235,wspace=.32)
    fig.text(.04,.89,'同预算下的闭环成功率差异',fontsize=18)
    fig.text(.04,.797,'PointMaze-medium   /   6 个种子   /   每组 50 个初态   /   正值表示新方法成功率较高',color='#405974')
    for j,ref in enumerate(['qrl_iid','qrlfast_iid']):
        a=axs[j]
        clean(a)
        a.axvline(0,color='#304052',lw=1)
        a.set_title(['相对原 QRL 目标','相对快速乘子 QRL'][j],loc='left',fontsize=13,pad=9)
        for k,col,dy,title in [('log8','#2362a4',-.14,'对数推远'),('lin8','#167966',.14,'线性推远')]:
            for t,bank in enumerate(('old','fresh','combined')):
                v=earlier[k+'-'+ref] if t==0 else more[bank][k][ref]
                mu=100*v['mean' if t==0 else 'change']
                l,r=np.array(v['interval'])*100
                a.plot([l,r],[t+dy,t+dy],c=col,lw=2.2)
                a.scatter(mu,t+dy,c=col,s=45,label=title if t==0 else None,zorder=3,edgecolors='white',linewidths=.6)
                a.text(r+.8,t+dy,f'{mu:+.1f}',va='center',color=col,fontsize=9)
        a.set(xlim=(-17,26),ylim=(2.5,-.5),yticks=[0,1,2],yticklabels=['原初态','新初态','合并'],xlabel='成功率之差（百分点）')
    axs[1].legend(frameon=False,loc='lower right',fontsize=9)
    fig.text(.045,.035,'线段为按训练种子及各任务内初态配对重抽样的 95% 百分位区间。两个方法与两组基线使用相同的真实初态。',fontsize=10,color='#465e73')
    fig.savefig(OUT/'comparison.png',dpi=160)
    plt.close(fig)
if __name__=='__main__':
    config()
    task4()
    benchmark()
