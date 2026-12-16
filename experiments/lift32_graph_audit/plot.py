"""Decision margins for each initialization. Run after summary."""
import json
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parents[2]/'results/lift32_graph_audit_20261214'
font=Path('/System/Library/Fonts/STHeiti Medium.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    name=font_manager.FontProperties(fname=str(font)).get_name()
else:
    name='Noto Sans CJK SC'
mpl.rcParams.update({'font.family':['DejaVu Sans',name],'font.size':11,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.titleweight':'semibold','axes.titlelocation':'left',
                     'xtick.color':'#526479','ytick.color':'#354558','text.color':'#153149',
                     'axes.titlecolor':'#153149','axes.labelcolor':'#526479','axes.titlepad':13})
with (OUT/'endpoints.csv').open() as f:
    rows=list(csv.DictReader(f))
blue,teal,gold,ink='#46638C','#088277','#CC643A','#153149'
fig,axes=plt.subplots(2,2,figsize=(13.4,8.8),gridspec_kw={'height_ratios':[1.,.95]})
fig.subplots_adjust(left=.131,right=.976,top=.847,bottom=.108,hspace=.62,wspace=.51)
fig.text(.033,.941,'路径选择是否纠正，取决于分差有没有跨过零',fontsize=19)
fig.text(.033,.899,'横轴为贵路线减便宜路线的首步评分。正值选对。圆点标出五个网络初值，数字为均值。',fontsize=11.5,color='#506477')

def margins(ax,title,items,lo,hi,ticks):
    ax.set_title(title,fontsize=13)
    ax.set_xlim(lo,hi)
    ax.set_ylim(-.60,len(items)-.4)
    ax.set_xticks(ticks)
    ax.grid(axis='x',color='#e1e8ee',lw=.85)
    ax.axvspan(0,hi,color='#f0f9f5',zorder=-1)
    ax.axvline(0,c=ink,lw=1.2)
    ax.set_yticks(np.arange(len(items)),[k[2] for k in items[::-1]])
    ax.tick_params(length=0,pad=7)
    for y,(case,method,label,col) in enumerate(items[::-1]):
        g=np.array([float(r['gap']) for r in rows if r['case']==case and r['method']==method])
        assert len(g)==5
        ax.hlines(y,0,g.mean(),color=col,linewidth=3,alpha=.45)
        ax.scatter(g,y+np.linspace(-.14,.14,5),c=col,alpha=.88,s=26,zorder=3,ec='white',lw=.45)
        right=g.mean()>=0
        x=(g.max() if right else g.min())+(1 if right else -1)*.025*(hi-lo)
        ax.text(x,y,f'{g.mean():+.3f}',va='center',ha='left' if right else 'right',size=10.8,color=col)

margins(axes[0,0],'A    六节点  /  只改变查询分布',[
    ('u_heavy','qrl','偏向便宜路   QRL',blue),('u_heavy','lift32','lift32',teal),
    ('v_heavy','qrl','偏向贵路   QRL',blue),('v_heavy','lift32','lift32',teal)],-.55,1.04,[-.5,-.25,0,.25,.5,.75,1.])
margins(axes[0,1],'B    256 状态  /  路线成本为 127 和 129',[
    ('long','qrl','QRL',blue),('long','lift32','lift32',teal),('long','lift256','p = 256',gold),
    ('long','lift_ramp','32 → 256',gold)],-2.75,.87,[-2.5,-2,-1.5,-1,-.5,0,.5])
margins(axes[1,0],'C    256 状态  /  接近的平方违约量',[
    ('long','lift_sq192','平方对照 192',blue),('long','lift192','p = 192',gold),
    ('long','lift_sq256','平方对照 256',blue),('long','lift256','p = 256',gold)],-.20,.35,[-.2,-.1,0,.1,.2,.3])
ax=axes[1,1]
ax.set_title('D    PointMaze 任务 3  /  10 万步，50 个初态',fontsize=13)
meta=json.loads((OUT/'pointmaze.json').read_text())['same_updates']['100000']
y=np.arange(4)[::-1]
for method,offset,c,label in [('qrl',.16,blue,'历史 QRL  (1024)'),('lift',-.16,teal,'lift32  (256)')]:
    m=meta[method]
    hits=[m[t]['task_hits'][2] for t in ('real','latent','actor')]+[m['task_successes'][2]]
    ax.barh(y+offset,hits,height=.26,color=c,label=label)
    for k,h in enumerate(hits):
        ax.text(h+.65,y[k]+offset,str(h),va='center',color=c,size=10)
ax.set_xlim(0,51)
ax.set_yticks(y,['真实后继','潜在后继','策略首步','实际成功'])
ax.tick_params(length=0,pad=7)
ax.grid(axis='x',color='#e1e8ee',lw=.85)
ax.set_axisbelow(True)
ax.legend(loc='lower right',frameon=False,fontsize=10)
fig.text(.033,.021,'C 中平方对照沿用同一输入变换和推远项。D 前三行是 121 个候选动作中的参考最优命中数，末行为连续策略的闭环结果。',fontsize=10,color='#506477')
fig.savefig(OUT/'decisions.png',dpi=170)
plt.close(fig)
