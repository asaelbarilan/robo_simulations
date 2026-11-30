"""Run a finite-candidate mechanism diagnostic; no paper-figure reproduction.

python experiments_anchor.py --seeds 5 --steps 15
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
from uavsim.exploration import ExplorationConfig, ExplorationModel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,default=5)
    parser.add_argument('--steps',type=int,default=15)
    parser.add_argument('--output',default='outputs/anchor_diagnostic')
    args=parser.parse_args()
    if args.seeds<1 or args.steps<1: parser.error('Positive seeds and steps required')
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=True)
    config=ExplorationConfig()
    model=ExplorationModel(config)
    runs=[]
    start=time.perf_counter()
    for seed in range(1060,1060+args.seeds):
        for mode in ['private','social','welfare']:
            run=model.rollout(mode,seed,args.steps)
            runs.append(run)
            print(f'{seed} {mode}: uncertainty={run["mean_uncertainty"]:.5f}',flush=True)
        (out/'runs.json').write_text(json.dumps(runs,indent=2),encoding='utf8')
    pairs=[]
    for seed in range(1060,1060+args.seeds):
        by={r['mode']:r for r in runs if r['seed']==seed}
        error=float(np.max(np.abs(np.array(by['social']['paths'])-by['welfare']['paths'])))
        pairs.append(dict(seed=seed,social_welfare_path_max_error=error,
            social_welfare_choices_equal=by['social']['choices']==by['welfare']['choices'],
            social_minus_private_uncertainty=by['social']['mean_uncertainty']-by['private']['mean_uncertainty'],
            social_minus_private_weighted_exposure=by['social']['value_weighted_exposure']-by['private']['value_weighted_exposure']))
    summary=dict(kind='Finite candidate mechanism diagnostic, not author reproduction',
        source='https://arxiv.org/html/2608.28409v1',config=asdict(config),steps=args.steps,
        seeds=list(range(1060,1060+args.seeds)),paired_results=pairs,
        all_social_welfare_decisions_equal=all(p['social_welfare_choices_equal'] for p in pairs),
        elapsed_seconds=time.perf_counter()-start,
        conventions=[
            'Shared exact history and all current planned trajectories; no message-free claim.',
            'Midpoint quadrature on 40x40 cells; first planned pose fixed, past poses not double-counted.',
            'alpha=0.1 and beta=0.1 are reconstruction choices, not recovered experiment parameters.',
            'Literal signed kappa=(1-rho)*exp(-rho), self-overlap included per equation 4.',
            'Private utility from equations 4,6,16,22,23; does not use ambiguous expanded equation 24.',
            'Nine straight-path candidates including stay; random common orientation; one sequential sweep.',
            'Executed next waypoint exactly; no aircraft dynamics, collision filter, sampled failures or training.',
            'Risk planning uses full planned coverage; exposure evaluation uses executed history only.',
            'Small development-seed sample; no significance or novelty claim.'
        ],source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['src/uavsim/exploration.py','experiments_anchor.py']})
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,mode in zip(axes,['private','social','welfare']):
        run=next(r for r in runs if r['seed']==1060 and r['mode']==mode)
        paths=np.array(run['paths'])
        X=model.grid[:,0].reshape(config.grid_size,config.grid_size)
        Y=model.grid[:,1].reshape(config.grid_size,config.grid_size)
        ax.contour(X,Y,model.hazard(model.grid).reshape(X.shape),levels=[.2,.5,.8],colors='gray',alpha=.5)
        for i in range(4):
            ax.plot(paths[:,i,0],paths[:,i,1],'-o',ms=2,label=f'agent {i}, value {config.values[i]:g}')
            ax.scatter(*paths[0,i],marker='s',s=20)
        ax.set(xlim=(-1.5,1.5),ylim=(-1,1),title=f'{mode}: uncertainty {run["mean_uncertainty"]:.3f}')
        ax.set_aspect('equal')
    axes[0].legend(fontsize=7)
    fig.suptitle('Candidate-planner diagnostic, seed 1060 | shared information | no physical flight or failures')
    fig.savefig(out/'trajectories.png',dpi=150)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
