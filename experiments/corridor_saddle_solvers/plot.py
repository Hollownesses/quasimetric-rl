"""Plot all predeclared solver outcomes and clearly labeled illustrative traces."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path); args=parser.parse_args()
    out=args.output.resolve(); results=json.loads((out/'results.json').read_text())['runs']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':170,'figure.facecolor':'white'})
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors={'pgda':'#b91c1c','eg':'#d97706','pdhg':'#0f766e'}
    for r in results:
        s=r['spec']
        if s['kind']!='table': continue
        h=json.loads((out/s['id']/'history.json').read_text()); c=colors[s['algorithm']]; label=s['algorithm'].upper()
        x=[v['gradient_calls'] for v in h]
        axs[0,0].plot(x,np.maximum([v['P']-32 for v in h],1e-8),label=label,color=c)
        axs[0,1].plot(x,np.maximum([v['D'] for v in h],1e-8),label=label,color=c)
        with np.load(out/s['id']/'profiles.npz') as z:
            # PGDA explodes; show convergent candidates at readable profile scales.
            if s['algorithm']!='pgda':
                axs[1,0].plot(range(32),z['w'][-1]/32,label=label,color=c)
                axs[1,1].plot(range(33),z['u'][-1],label=label,color=c)
    for ax in axs[0]: ax.set_yscale('log'); ax.set_xlabel('Operator-equivalent calls'); ax.axvspan(36000,40000,color='#94a3b8',alpha=.15)
    axs[0,1].axhline(.01,color='black',ls='--',lw=1,label='Deficit limit')
    axs[1,0].axhline(1,color='black',ls='--',lw=1,label='Optimal flow'); axs[1,0].set_xlabel('Edge index')
    axs[1,1].plot(range(33),np.arange(32,-1,-1),color='black',ls='--',lw=1,label='Optimal dual'); axs[1,1].set_xlabel('State index')
    for ax,title in zip(axs.ravel(),['Full penalty minus optimum','All-node positive deficit','Final flow: EG and PDHG','Final dual: EG and PDHG']):
        ax.set_title(title,loc='left',fontweight='bold'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle('Direct flow / dual coordinates: identical problem and initial state',fontweight='bold',fontsize=14)
    fig.savefig(out/'table_solvers.png'); fig.savefig(out/'table_solvers.svg'); plt.close(fig)

    rows=[('adam',.9),('adam',0.),('extraadam',.9),('extraadam',0.)]; lrs=[.0003,.0001,.00003]
    stable=np.zeros((4,3)); final=np.zeros((4,3)); worstD=np.zeros((4,3))
    for i,(algo,beta) in enumerate(rows):
        for j,lr in enumerate(lrs):
            found=[r for r in results if r['spec']['kind']=='neural' and r['spec']['algorithm']==algo and r['spec']['beta1']==beta and r['spec']['lr']==lr]
            assert len(found)==3
            stable[i,j]=sum(r['tail']['stable_pass'] for r in found)
            final[i,j]=sum(r['final']['joint_pass'] for r in found)
            worstD[i,j]=max(r['tail']['D_max'] for r in found)
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for ax,values,title in zip(axs,[final,stable],['Fixed endpoint passes / 3 seeds','Entire final 10% stable / 3 seeds']):
        ax.imshow(values,vmin=0,vmax=3,cmap='YlGn',aspect='auto')
        ax.set_xticks(range(3),['3e-4','1e-4','3e-5']); ax.set_xlabel('Learning rate')
        ax.set_yticks(range(4),[f'{a.title()}, beta1={b:g}' for a,b in rows])
        ax.set_title(title,fontweight='bold')
        for i in range(4):
            for j in range(3): ax.text(j,i,f'{int(values[i,j])}/3',ha='center',va='center',fontsize=16,color='white' if values[i,j]>2 else '#111827')
    fig.suptitle('All 36 neural runs: same 40,000 full-batch gradient budget',fontweight='bold',fontsize=14)
    fig.savefig(out/'neural_grid.png'); fig.savefig(out/'neural_grid.svg'); plt.close(fig)

    groups=[]
    for algo,beta in rows:
        for lr in lrs:
            group=[r for r in results if r['spec']['kind']=='neural' and r['spec']['algorithm']==algo and r['spec']['beta1']==beta and r['spec']['lr']==lr]
            groups.append((sum(r['tail']['stable_pass'] for r in group),-max(r['tail']['P_max'] for r in group),group))
    illustrated=sorted(groups,key=lambda x:(x[0],x[1]),reverse=True)[0][2]
    chosen=illustrated[0]['spec']
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    axs=axes.ravel()
    for r,c in zip(illustrated,['#2563eb','#d97706','#0f766e']):
        h=json.loads((out/r['spec']['id']/'history.json').read_text()); x=[v['gradient_calls'] for v in h]
        axs[0].plot(x,[v['P'] for v in h],c=c,label=f"Seed {r['spec']['seed']}")
        axs[1].plot(x,np.maximum([v['D'] for v in h],1e-9),c=c,label=f"Seed {r['spec']['seed']}")
        axs[2].plot(x,np.maximum([v['dual_violation'] for v in h],1e-9),c=c,label=f"Seed {r['spec']['seed']}")
        with np.load(out/r['spec']['id']/'profiles.npz') as z:
            axs[3].plot(range(32),-np.diff(z['u'][-1]),c=c,label=f"Seed {r['spec']['seed']}")
    axs[0].axhline(32,c='black',ls='--',lw=1); axs[0].set_title('Complete penalty P',loc='left',fontweight='bold')
    axs[1].axhline(.01,c='black',ls='--',lw=1); axs[1].set_yscale('log'); axs[1].set_title('All-node deficit D',loc='left',fontweight='bold')
    axs[2].axhline(.05,c='black',ls='--',lw=1); axs[2].set_yscale('log'); axs[2].set_title('Maximum dual constraint violation',loc='left',fontweight='bold')
    axs[3].axhline(1,c='black',ls='--',lw=1,label='Optimal drop'); axs[3].axhline(1.05,c='#b91c1c',ls=':',lw=1,label='Acceptance upper limit')
    axs[3].set_title('Final potential drop on each edge',loc='left',fontweight='bold'); axs[3].set_xlabel('Edge index')
    for ax in axs[:3]:
        ax.axvspan(36000,40000,color='#94a3b8',alpha=.15); ax.set_xlabel('Full-batch gradient evaluations')
    for ax in axs: ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle(f"Illustrative grid choice: {chosen['algorithm']}, beta1={chosen['beta1']:g}, lr={chosen['lr']:g}",fontweight='bold',fontsize=13)
    fig.savefig(out/'neural_illustration.png'); fig.savefig(out/'neural_illustration.svg'); plt.close(fig)
    (out/'plot_selection.json').write_text(json.dumps(dict(posthoc_illustration=True,rule='Most stable seeds, then lowest worst tail P; all grid cells shown separately.',chosen=chosen),indent=2)+'\n')
    print('Saved table_solvers, neural_grid, neural_illustration (PNG/SVG).')


if __name__=='__main__': main()
