"""First repeated-horizon reconstruction run; NOT reproduction of paper figures.

Uses existing audited equations module unchanged. All missing paper settings are
declared before running, not tuned to reproduce the qualitative result.
Run from repository: python scripts/anchor_reconstruction_pilot.py
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from uavsim.exploration import ExplorationModel, ExplorationConfig

OUT = ROOT/'examples/anchor_reconstruction_pilot_v1'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(source='https://arxiv.org/html/2608.28409v1',
        status='Independent partial reconstruction; not author code or reproduced figures',
        seeds=[1601,1602,1603], steps=15, optimizer='projected', iterations=4,
        config=ExplorationConfig().__dict__,
        missing_author_settings=['alpha','beta','optimizer budget and step size',
            'warm-start perturbation distribution','simulation duration','quadrature'],
        declared_differences=['15 executed steps; paper duration unresolved',
            'Fresh random direction at each round, not shifted warm-start trajectories',
            'alpha=beta=0.1 chosen, not recovered',
            'Finite differences and Dykstra projection with Armijo backtracking',
            'No physical controller, barrier certificates, or sampled failures'],
        module_sha256=hashlib.sha256((ROOT/'src/uavsim/exploration.py').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows=[]
    for seed in protocol['seeds']:
        for mode in ['private','social']:
            r=ExplorationModel().rollout(mode,seed,steps=15,optimizer='projected',iterations=4)
            paths=np.array(r['paths'])
            assert np.max(np.linalg.norm(np.diff(paths,axis=0),axis=-1)) <= .2+1e-8
            assert np.all(paths >= [-1.5,-1]) and np.all(paths <= [1.5,1])
            distances=[np.linalg.norm(paths[:,i]-paths[:,j],axis=-1) for i in range(4) for j in range(i)]
            r['minimum_executed_pairwise_distance']=float(np.min(distances))
            r['raw_executed_exposure']=float(sum(r['exposure']))
            (OUT/f'{mode}_{seed}.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
            rows.append(r)
            print(json.dumps({k:r[k] for k in ['mode','seed','mean_uncertainty','value_weighted_exposure']}),flush=True)
    summary={mode:{key:float(np.mean([r[key] for r in rows if r['mode']==mode])) for key in
        ['mean_uncertainty','raw_executed_exposure','value_weighted_exposure','minimum_executed_pairwise_distance']}
        for mode in ['private','social']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
    model=ExplorationModel()
    for ax,mode in zip(axs,['private','social']):
        r=next(r for r in rows if r['seed']==1601 and r['mode']==mode)
        p=np.array(r['paths'])
        grid=model.grid.reshape(40,40,2)
        ax.contour(grid[:,:,0],grid[:,:,1],model.hazard(model.grid).reshape(40,40),colors='gray',alpha=.5)
        for i in range(4):
            ax.plot(p[:,i,0],p[:,i,1],'.-',label=f'Robot {i+1}')
            ax.plot(*p[0,i],marker='s',color='black',markersize=4)
        ax.set_title(mode); ax.set_aspect('equal'); ax.set_xlim(-1.5,1.5); ax.set_ylim(-1,1)
    axs[1].legend(fontsize=7)
    fig.suptitle('Partial reconstruction: first declared seed, 15 steps; not paper Figure 1')
    fig.tight_layout(); fig.savefig(OUT/'paths.png',dpi=150); plt.close(fig)
    print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
