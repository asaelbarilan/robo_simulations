"""Empirical mean tradeoffs across tested planners, not an optimality frontier."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
out=ROOT/'examples/projected_sensitivity'
runs=json.loads((out/'runs.json').read_text())
points=[]
for scale in [.01,.1,1.]:
    for overlap in [True,False]:
        for mode in ['private','social']:
            group=[r for r in runs if r['scale']==scale and r['self_overlap']==overlap and r['mode']==mode]
            assert len(group)==5
            points.append(dict(scale=scale,self_overlap=overlap,mode=mode,
                uncertainty=float(np.mean([r['mean_uncertainty'] for r in group])),
                fixed_asset_exposure=float(np.mean([r['fixed_asset_exposure'] for r in group]))))
for p in points:
    p['dominated_by']=[i for i,q in enumerate(points) if
        q['uncertainty']<=p['uncertainty'] and q['fixed_asset_exposure']<=p['fixed_asset_exposure'] and
        (q['uncertainty']<p['uncertainty'] or q['fixed_asset_exposure']<p['fixed_asset_exposure'])]
    p['nondominated_in_tested_means']=not p['dominated_by']
result=dict(kind='Empirical Pareto comparison of tested means only',
    directions='Minimize uncertainty and fixed-asset exposure; same domain/hazard/process and evaluation weights',
    limits=['Five paired development seeds; no uncertainty-qualified dominance claim',
            'Self-overlap and value scales change planner objectives, not evaluation metrics',
            'Nondominance is relative to twelve tested configurations, not all feasible policies',
            'No optimality, statistical significance, physical risk probability or altruism claim'],points=points)
(out/'pareto.json').write_text(json.dumps(result,indent=2),encoding='utf8')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
for i,p in enumerate(points):
    ax.scatter(p['fixed_asset_exposure'],p['uncertainty'],marker='o' if p['mode']=='social' else 's',
               color='#1d72b8' if p['self_overlap'] else '#de7e24',s=65)
for scale in [.01,.1,1.]:
    group=[p for p in points if p['scale']==scale]
    ax.annotate(f'lambda scale={scale:g}',
        (np.mean([p['fixed_asset_exposure'] for p in group]),np.mean([p['uncertainty'] for p in group])),
        xytext=(12,14),textcoords='offset points',fontsize=9)
front=sorted([p for p in points if p['nondominated_in_tested_means']],key=lambda p:p['fixed_asset_exposure'])
ax.plot([p['fixed_asset_exposure'] for p in front],[p['uncertainty'] for p in front],ls='--',c='gray',label='Nondominated tested means')
ax.set(xlabel='Exposure weighted by fixed asset values (lower is better)',ylabel='Mean uncertainty (lower is better)',
       title='12 tested planner configurations | 5 seeds each\nCircle=social, square=private; blue=self-overlap, orange=no self-overlap')
ax.legend()
fig.savefig(out/'pareto.png',dpi=160)
plt.close(fig)
print(json.dumps({'points':len(points),'nondominated_tested_means':sum(p['nondominated_in_tested_means'] for p in points)}))
