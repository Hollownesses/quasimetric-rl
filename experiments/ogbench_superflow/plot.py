"""Standalone scientific plots from completed evaluation artifacts."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle


def plot(out,result,f,geometry):
    keys=list(result['arms'])
    fig,axs=plt.subplots(1,len(keys),figsize=(16,4),sharex=True,sharey=True)
    colors=['#475569','#c2410c','#ea580c','#0369a1','#0284c7']
    for ax,key,color in zip(axs,keys,colors):
        for x,y in geometry['wall_centers']:
            u=geometry['unit'];ax.add_patch(Rectangle((x-u/2,y-u/2),u,u,color='#e2e8f0'))
        with np.load(out/key/'rollouts/probe.npz') as data:
            path=data['observations'];goal=data['goal']
        ax.plot(path[:,0],path[:,1],color=color,lw=1.5)
        ax.scatter(path[0,0],path[0,1],color='black',s=18,zorder=4)
        ax.scatter(path[-1,0],path[-1,1],color=color,marker='x',s=35,zorder=4)
        ax.add_patch(Circle(goal,1,fill=False,color='#16a34a',lw=1.2))
        r=result['arms'][key]['execution']['probe']
        ax.set_title(f'{key}\n{"success" if r["success"] else "failed"}, {r["steps"]} steps',fontsize=10)
        ax.set_xlim(-2,22);ax.set_ylim(-2,22);ax.set_aspect('equal');ax.set_xlabel('x')
    axs[0].set_ylabel('y')
    fig.suptitle('Fixed physical start and goal: deterministic actor execution, 256-step cap',fontsize=12)
    fig.tight_layout();fig.savefig(out/'probe_paths.png',dpi=180);fig.savefig(out/'probe_paths.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    keys=[k for k in keys if k!='parent'];x=np.arange(4)
    for ax,cohort in zip(axs[:2],('query','official')):
        y=[result['arms'][k]['execution'][cohort]['success_rate'] for k in keys]
        ax.bar(x,y,color=colors[1:]);ax.set_ylim(0,1.05);ax.set_title(cohort+' success rate')
        ax.set_xticks(x,keys,rotation=20);ax.grid(axis='y',alpha=.2)
    m=[result['arms'][k]['probe']['m'] for k in keys]
    axs[2].bar(x,m,color=colors[1:]);axs[2].axhline(0,color='black',lw=.8)
    axs[2].set_title('Fixed action margin Q_B - Q_A');axs[2].set_xticks(x,keys,rotation=20)
    fig.suptitle('Same checkpoint, seed and offline data stream; fixed last update')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);fig.savefig(out/'comparison.pdf');plt.close(fig)
