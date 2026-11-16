"""Standalone scientific figures from frozen run outputs; no training."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path); args=parser.parse_args()
    out=args.output.resolve(); result=json.loads((out/'results.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':180,'figure.facecolor':'white'})
    colors=['#2563eb','#d97706','#0f766e']
    main_runs=[r for r in result['runs'] if r['arm']=='neural_neural']
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for r,color in zip(main_runs,colors):
        h=[json.loads(line) for line in (out/f"{r['arm']}_seed{r['seed']}"/'history.jsonl').read_text().splitlines()]
        x=[p['step'] for p in h]; label=f"Seed {r['seed']}"
        for ax,key in zip(axs.ravel(),['D','absorption','P','u_source']):
            y=np.array([p[key] for p in h]); ax.plot(x,np.maximum(y,1e-16) if key=='absorption' else y,color=color,lw=1.3,label=label)
    names=['Total positive flow deficit D','Goal absorption (unit source demand)',
           'Full penalty P = C + 64 D','Source multiplier u(0)']
    for ax,title in zip(axs.ravel(),names):
        ax.set_title(title,loc='left',fontweight='bold'); ax.set_xlabel('Full-batch updates'); ax.grid(alpha=.18)
    axs[0,0].axhline(.01,color='#111827',ls='--',lw=1,label='Acceptance limit 0.01')
    axs[0,1].set_yscale('log'); axs[0,1].axhline(1,color='#111827',ls='--',lw=1)
    axs[1,0].axhline(32,color='#111827',ls='--',lw=1,label='Exact optimum 32')
    axs[1,1].axhline(32,color='#111827',ls='--',lw=1); axs[1,1].set_ylim(-2,67)
    axs[0,0].legend(fontsize=8); axs[1,0].legend(fontsize=8)
    fig.suptitle('32-step corridor: every update contains every edge',fontsize=15,fontweight='bold')
    fig.savefig(out/'learning_curves.png'); fig.savefig(out/'learning_curves.svg'); plt.close(fig)

    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for r,color in zip(main_runs,colors):
        z=np.load(out/f"{r['arm']}_seed{r['seed']}"/'profiles.npz')
        axs[0,0].plot(np.arange(32),np.maximum(z['w'][-1]/32,1e-18),color=color,label=f"Seed {r['seed']}")
        axs[0,1].plot(np.arange(33),z['u'][-1],color=color,label=f"Seed {r['seed']}")
    labels={'neural_table':'Neural flow / table dual','table_neural':'Table flow / neural dual','table_table':'Table flow / table dual'}
    for r,color in zip(result['runs'][3:],['#7c3aed','#be123c','#475569']):
        z=np.load(out/f"{r['arm']}_seed{r['seed']}"/'profiles.npz')
        axs[1,0].plot(np.arange(32),z['w'][-1]/32,color=color,lw=1.4,label=labels[r['arm']])
        axs[1,1].plot(np.arange(33),z['u'][-1],color=color,lw=1.4,label=labels[r['arm']])
    for ax in axs[:,0]: ax.axhline(1,color='#111827',ls='--',lw=1,label='Required optimal flow 1')
    for ax in axs[:,1]: ax.plot(np.arange(33),np.arange(32,-1,-1),color='#111827',ls='--',lw=1,label='Feasible optimal dual 32 - i')
    axs[0,0].set_yscale('log')
    names=['Neural runs: final edge flow','Neural runs: final multiplier',
           'Predeclared controls: final edge flow','Predeclared controls: final multiplier']
    for k,(ax,title) in enumerate(zip(axs.ravel(),names)):
        ax.set_title(title,loc='left',fontweight='bold'); ax.set_xlabel('Edge index i' if k%2==0 else 'State index i')
        ax.grid(alpha=.18); ax.legend(fontsize=7,loc='best')
    fig.suptitle('Fixed endpoint at 20,000 updates; no checkpoint selection',fontsize=15,fontweight='bold')
    fig.savefig(out/'final_profiles.png'); fig.savefig(out/'final_profiles.svg'); plt.close(fig)
    print('Saved learning_curves and final_profiles as PNG and SVG.')


if __name__=='__main__': main()
