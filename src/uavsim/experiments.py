"""Factor sweeps ported from the abstract search/rescue study.

These are new continuous-world runs, not reproductions of old grid scores.
Exploratory seeds start at 1060; original held-out seeds 1..40 are unused.
"""
import csv
import json
from dataclasses import asdict
import numpy as np
from .swarm import Config, rollout
from .policies import LocalRescuer


def run(seeds,out):
    if seeds < 2: raise ValueError('Use at least two seeds')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    conditions=[('radio / no loss',True,True,-1,False),('radio / loss',True,True,0,False),
                ('no radio / no loss',False,True,-1,False),('no radio / loss',False,True,0,False),
                ('no reservations / loss',True,False,0,False),('mixed skills / loss',True,True,0,True)]
    configs=[]
    for name,radio,coordinate,loss,hetero in conditions:
        for seed in range(1060,1060+seeds):
            c=Config(seed=seed,duration=75,communication=radio,loss_agent=loss,heterogeneous=hetero)
            w=rollout(c,lambda i:LocalRescuer(i,coordinate=coordinate))
            rows.append(dict(condition=name,seed=seed,**w.metrics()))
            configs.append(dict(condition=name,coordinate=coordinate,config=asdict(c)))
        print(name, ':', np.mean([r['rescued'] for r in rows if r['condition']==name]),flush=True)
    with (out/'runs.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'manifest.json').write_text(json.dumps(configs,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[c[0] for c in conditions]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    summary=[]
    rng=np.random.default_rng(9407)
    for ax,metric,title in zip(axes,['rescued','survivors'],['Rescue completions (of 6)','Surviving drones (of 6)']):
        means=[]; lows=[]; highs=[]
        for name in names:
            values=np.array([r[metric] for r in rows if r['condition']==name],dtype=float)
            mean=values.mean(); boot=rng.choice(values,(3000,len(values))).mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975]); means.append(mean);lows.append(mean-lo);highs.append(hi-mean)
            summary.append(dict(condition=name,metric=metric,mean=mean,bootstrap95=[lo,hi]))
        ax.barh(names,means,xerr=[lows,highs],color=['#27b9d2','#526fe8','#d3a243','#f08060','#a87bd8','#63b982'],capsize=3)
        ax.set_xlim(0,6.5);ax.set_title(title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.suptitle(f'Exploratory local heuristics | {seeds} matched seeds | marginal bootstrap 95% intervals')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
