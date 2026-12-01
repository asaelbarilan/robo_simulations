"""Declared projected-planner sensitivity sweep, not original paper replication.

python experiments_projected.py --seeds 5 --steps 15 --iterations 4
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from uavsim.exploration import ExplorationConfig,ExplorationModel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--steps',type=int,default=15)
    p.add_argument('--iterations',type=int,default=4)
    args=p.parse_args()
    if min(args.seeds,args.steps,args.iterations)<1: p.error('All counts must be positive')
    out=ROOT/'outputs/projected_sensitivity'
    out.mkdir(parents=True,exist_ok=True)
    base=np.array([40.,40.,15.,15.])
    runs=[]
    started=time.perf_counter()
    manifest=dict(status='running',kind='Shared-information projected-planner sensitivity; not author reproduction',
        seeds=list(range(1060,1060+args.seeds)),steps=args.steps,iterations=args.iterations,
        scales=[.01,.1,1.],self_overlap=[True,False],modes=['private','social'],
        fixed_evaluation_asset_values=base.tolist(),
        choices=['Global lambda scaling changes private risk penalty but preserves social value ratios.',
                 'Evaluation asset values fixed across all scales; do not compare changing weighted objectives as outcomes.',
                 'alpha=beta=.1; grid=40x40 midpoint; literal signed information surrogate.',
                 'Self-overlap inclusion versus exclusion is an explicit formula interpretation ablation.',
                 'Four ascent iterations per agent by default, one sequential sweep; random feasible straight-path initialization.',
                 'Hazard is exposure, not a sampled probability of irreversible failure.',
                 'No messages removed, no UAV dynamics, no RL or physical demonstration in these runs.',
                 'Development seeds; no inferential significance claim; report all tested conditions.'],
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['src/uavsim/exploration.py','experiments_projected.py']})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    for scale in manifest['scales']:
        for overlap in manifest['self_overlap']:
            config=ExplorationConfig(values=tuple(base*scale),self_overlap=overlap)
            model=ExplorationModel(config)
            for seed in manifest['seeds']:
                for mode in manifest['modes']:
                    run=model.rollout(mode,seed,args.steps,optimizer='projected',iterations=args.iterations)
                    run.update(scale=scale,self_overlap=overlap,config=asdict(config),
                               fixed_asset_exposure=float(base@np.array(run['exposure'])),
                               raw_exposure=float(sum(run['exposure'])))
                    paths=np.array(run['paths'])
                    distances=[np.linalg.norm(paths[:,i]-paths[:,j],axis=1) for i in range(4) for j in range(i+1,4)]
                    run['minimum_pair_distance']=float(np.min(distances))
                    run['path_length']=float(np.linalg.norm(np.diff(paths,axis=0),axis=2).sum())
                    runs.append(run)
                    (out/'runs.json').write_text(json.dumps(runs,indent=2),encoding='utf8')
                    print(f'{len(runs)}/{6*args.seeds*2} scale={scale} overlap={overlap} seed={seed} {mode} uncertainty={run["mean_uncertainty"]:.4f}',flush=True)
    summaries=[]
    for scale in manifest['scales']:
        for overlap in manifest['self_overlap']:
            selected=[r for r in runs if r['scale']==scale and r['self_overlap']==overlap]
            pairs=[]
            for seed in manifest['seeds']:
                a=next(r for r in selected if r['seed']==seed and r['mode']=='social')
                b=next(r for r in selected if r['seed']==seed and r['mode']=='private')
                pairs.append({metric:a[metric]-b[metric] for metric in ['mean_uncertainty','fixed_asset_exposure','raw_exposure','minimum_pair_distance','path_length']})
            summaries.append(dict(scale=scale,self_overlap=overlap,paired_social_minus_private=pairs,
                mean_difference={metric:float(np.mean([x[metric] for x in pairs])) for metric in pairs[0]},
                observed_range={metric:[float(min(x[metric] for x in pairs)),float(max(x[metric] for x in pairs))] for metric in pairs[0]}))
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf8')
    manifest.update(status='complete',runs=len(runs),elapsed_seconds=time.perf_counter()-started)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,metric,title in zip(axes,['mean_uncertainty','fixed_asset_exposure'],['Uncertainty difference (lower is better)','Fixed-asset exposure difference (lower is better)']):
        for overlap,marker in [(True,'o'),(False,'s')]:
            rows=[s for s in summaries if s['self_overlap']==overlap]
            means=np.array([s['mean_difference'][metric] for s in rows])
            limits=np.array([s['observed_range'][metric] for s in rows])
            ax.errorbar([s['scale'] for s in rows],means,yerr=[means-limits[:,0],limits[:,1]-means],marker=marker,capsize=3,label=f'self-overlap={overlap}')
        ax.axhline(0,color='gray',linewidth=.8)
        ax.set(xscale='log',xlabel='Global lambda scale (value ratios fixed)',title=title)
        ax.legend(fontsize=8)
    fig.suptitle(f'Social minus private | {args.seeds} paired development seeds | bars: observed range, not CI')
    fig.savefig(out/'sensitivity.png',dpi=160)
    plt.close(fig)
    print(json.dumps({'status':manifest['status'],'runs':len(runs),'seconds':manifest['elapsed_seconds']}))


if __name__=='__main__': main()
