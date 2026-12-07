"""Paired long-distance MAE differences for the four training seeds."""
from io import BytesIO

import numpy as np


def paired_figure(tables,selection,fmt='svg'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.lines as ml
    custom=['shifted','extended','delayed','switch_column']
    cases=[*custom,'play',*selection]
    labels=['Shifted canvas','Extended suffix','Delayed merge','Switch column','Play episode 358']
    for info in selection.values():
        a,b=info['first_cells']
        labels.append(f'New ({a[0]},{a[1]}) / ({b[0]},{b[1]})')
    data={(r['case'],r['seed'],r['method'],r['frequency'],r['split']):r for r in tables['distances'] if r['step']==2048}
    colors=('#265d8c','#cd7237','#208273','#754e94')
    with plt.rc_context({'svg.hashsalt':'powderworld3-paired','font.size':9,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axs=plt.subplots(1,2,figsize=(9.4,4.5),sharey=True)
        for ax,field,title in zip(axs,('mae','aligned_mae'),('Delivered distance','One-step mean aligned')):
            for j,case in enumerate(cases):
                split='heldout' if case in selection else 'train'
                for seed in range(4):
                    f='a' if case in custom else 'natural'
                    b=data.get((case,seed,'B',f,split))
                    squares=[data.get((case,seed,'budget',w,split)) for w in (('a','b') if case in custom else ('natural',))]
                    if b is None or not all(squares):
                        continue
                    gap=np.mean([r[field] for r in squares])-b[field]
                    ax.scatter(gap,j+(seed-1.5)*.115,s=21,c=colors[seed],zorder=3)
            ax.axvline(0,color='#222222',lw=.9)
            ax.axhline(4.5,color='#879398',lw=.65,ls='--')
            ax.set_title(title)
            ax.grid(axis='x',lw=.55,alpha=.28)
            ax.set_xlabel('Budget squared MAE minus B (native steps)')
            ax.set_yticks(range(len(cases)),labels)
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y',length=0)
        axs[0].set_ylim(len(cases)-.5,-.5)
        handles=[ml.Line2D([],[],marker='o',color=c,ls='',markersize=5,label=f'Seed {i}') for i,c in enumerate(colors)]
        fig.legend(handles=handles,ncol=4,loc='upper center',frameon=False,bbox_to_anchor=(.55,1))
        fig.subplots_adjust(top=.83,left=.22,right=.98,bottom=.15,wspace=.15)
        buf=BytesIO()
        fig.savefig(buf,format=fmt,metadata={'Date':None} if fmt=='svg' else {})
        plt.close(fig)
        return buf.getvalue()
