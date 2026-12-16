"""Learning curves for the neural feedback controller, evaluation only."""
import csv
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parents[2]/'results/qrl_power_adaptive_20261214'
font=Path('/System/Library/Fonts/STHeiti Medium.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    name=font_manager.FontProperties(fname=str(font)).get_name()
else:
    name='Noto Sans CJK SC'
mpl.rcParams.update({'font.family':['DejaVu Sans',name],'font.size':10.5,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.titleweight':'semibold','axes.titlelocation':'left',
                     'xtick.color':'#526479','ytick.color':'#354558','text.color':'#153149',
                     'axes.titlecolor':'#153149','axes.labelcolor':'#526479','axes.titlepad':13})
with (OUT/'windows.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['name']=='long']
def lines(k,method='coupled'):
    return np.asarray([float(r[k]) for r in rows if r['method']==method]).reshape(5,-1)
x=lines('step')[0]/1000
blue,red,green,ink='#476488','#BE542B','#067766','#172B44'
fig,aa=plt.subplots(2,2,figsize=(13,8.2))
fig.subplots_adjust(left=.075,right=.97,top=.838,bottom=.125,wspace=.27,hspace=.53)
fig.text(.035,.938,'幂次随训练动态变化，长路径在后期才稳定选对',fontsize=18)
fig.text(.035,.892,'A、B 为 256 状态图。实线与浅色带为联动版五个初值的中位数与范围，深色点线为加入阻尼后的中位数。',color='#506477')
def band(ax,key,col):
    z=lines(key)
    ax.fill_between(x,z.min(0),z.max(0),color=col,alpha=.14,lw=0)
    ax.plot(x,np.median(z,axis=0),color=col,lw=2)
    ax.plot(x,np.median(lines(key,'damped'),axis=0),color='#272039',lw=1.5,ls=':')
    ax.set_xlim(0,15)
    ax.set_xticks([0,3,6,9,12,15])
    ax.set_xlabel('Adam 更新步数（千）')
for ax in aa.flat:
    ax.grid(axis='y',color='#DFE7EF',lw=.8)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
a,b,c,d=aa.flat
a.set_title('A    长路径  /  幂次 p 的变化')
band(a,'p',blue)
a.set_yscale('log')
a.set_yticks([2,10,32,100,300,1000,3000],[2,10,32,100,300,1000,3000])
a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
a.axhline(95.77,color=red,ls='--',lw=1)
a.text(.1,230,'固定目标的理论零点约 95.77',color=red,size=9.5)
b.set_title('B    长路径  /  真实首步成本加后继距离的分差')
band(b,'gap',green)
b.set_ylim(-.72,.48)
b.axhline(0,color=ink,lw=1)
b.axvspan(14,15,color=green,alpha=.08)
b.text(8,.31,'末期 55 个读数全部为正',color=green)
b.text(7,-.63,'负值选 129 步，正值选 127 步',color='#506477',size=9.5)
c.set_title('C    稀有边  /  末点选对的网络数（共 5 个）')
s=json.loads((OUT/'summary.json').read_text())
modes=['iid','price','rms','fresh','coupled']
labels=['普通随机','缓存价格','历史均方根','即时价格','全量加权']
z=[next(r['correct'] for r in s if r['name']=='rare' and r['method']==m) for m in modes]
c.bar(np.arange(5),z,color=[red,blue,blue,green,green],width=.63)
c.set_xticks(np.arange(5),labels)
c.set_ylim(0,6.2)
for i,y in enumerate(z):
    c.text(i,y+.16,str(y),ha='center',size=12)
d.set_title('D    PointMaze  /  1,000 步的闭环成功回合数')
t=json.loads((OUT/'pointmaze/summary.json').read_text())
z=[r['successes'] for r in t]
d.bar(range(len(z)),z,color=[blue,blue,blue,green],width=.58)
d.set_xticks(range(len(z)),['QRL','cap32','lift32','自适应'])
d.set_ylim(0,1.24*max(z))
for i,y in enumerate(z):
    d.text(i,y+.03*max(z),str(y),ha='center',size=12)
fig.text(.045,.036,'即时价格每步扫描全日志，只在稀有边图中验证。PointMaze 使用普通随机批次，单个训练种子，五个任务各 50 回合。',size=10,color='#506477')
fig.savefig(OUT/'feedback.png',dpi=145)
plt.close(fig)
