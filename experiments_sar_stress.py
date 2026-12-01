"""Predeclared civilian SAR factorial; no policy tuning or model training.

python experiments_sar_stress.py
"""
from dataclasses import asdict
from itertools import product
from pathlib import Path
import hashlib,json,sys,time
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from uavsim.swarm import Config,rollout
from uavsim.policies import LocalRescuer
from uavsim.replay import export

FACTORS={'communication':[False,True],'loss_agent':[-1,0],'hazard_rate':[0.,.02],'coalition':[1,2]}
METRICS=['rescued_fraction','completed','capped_completion_time','survivors_at_endpoint','losses_before_endpoint','losses_after_completion','messages']


def main():
    out=ROOT/'outputs/sar_stress'
    out.mkdir(parents=True,exist_ok=True)
    seeds=list(range(2060,2070))
    started=time.perf_counter()
    manifest=dict(status='running',seeds=seeds,factors=FACTORS,
        fixed=dict(agents=6,tasks=12,duration=40,sensor_range=6,scene='open',heterogeneous=False,dwell=2,loss_time=12),
        policy=dict(name='LocalRescuer',coordinate=True,social_weight=1,trained=False),
        protocol='Predeclared research/next_sar_protocol.json; all sixteen combinations retained',
        replay_selection='First seed 2060, coalition 2, scheduled loss 0, hazard .02, both radio settings; chosen before outcomes',
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['experiments_sar_stress.py','src/uavsim/swarm.py','src/uavsim/policies.py','src/uavsim/core/kinematics.py','src/uavsim/replay.py']})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    rows=[]
    identities={}
    for combination in product(*FACTORS.values()):
        setting=dict(zip(FACTORS,combination))
        for seed in seeds:
            c=Config(seed=seed,**manifest['fixed'],**setting)
            record=seed==2060 and c.coalition==2 and c.loss_agent==0 and c.hazard_rate==.02
            w=rollout(c,lambda i:LocalRescuer(i,coordinate=True,social_weight=1),record=record)
            identity=(hashlib.sha256(np.array([t['position'] for t in w.tasks]).tobytes()).hexdigest(),
                      hashlib.sha256(w.hazard_draw.tobytes()).hexdigest(),hashlib.sha256(w.radio_draw.tobytes()).hexdigest())
            if seed in identities: assert identities[seed]==identity,'Scenario pairing failed'
            identities[seed]=identity
            row=dict(seed=seed,**setting,config=asdict(c),**w.metrics(),**w.mission_metrics(),events=w.events)
            rows.append(row)
            if record:
                replay=out/('replay_radio' if c.communication else 'replay_no_radio')
                export(w,replay)
                (replay/'mission_metrics.json').write_text(json.dumps(w.mission_metrics(),indent=2),encoding='utf8')
        (out/'runs.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
        print(f'{len(rows)}/160 {setting}: mean rescued={np.mean([r["rescued"] for r in rows[-10:]]):.2f}',flush=True)
    summaries=[]
    for combination in product(*FACTORS.values()):
        setting=dict(zip(FACTORS,combination))
        selected=[r for r in rows if all(r[k]==v for k,v in setting.items())]
        summaries.append(dict(**setting,means={m:float(np.mean([r[m] for r in selected])) for m in METRICS},
                              rescued_range=[min(r['rescued'] for r in selected),max(r['rescued'] for r in selected)]))
    rng=np.random.default_rng(8813)
    contrasts=[]
    for factor,levels in FACTORS.items():
        other={k:v for k,v in FACTORS.items() if k!=factor}
        for values in product(*other.values()):
            fixed=dict(zip(other,values))
            selected=[r for r in rows if all(r[k]==v for k,v in fixed.items())]
            comparison=dict(factor=factor,contrast=f'{levels[1]} minus {levels[0]}',other_factors=fixed,metrics={})
            for metric in METRICS:
                diffs=[]
                for seed in seeds:
                    a=next(r for r in selected if r['seed']==seed and r[factor]==levels[1])
                    b=next(r for r in selected if r['seed']==seed and r[factor]==levels[0])
                    diffs.append(float(a[metric])-float(b[metric]))
                boot=rng.choice(diffs,(3000,len(diffs))).mean(axis=1)
                comparison['metrics'][metric]=dict(mean=float(np.mean(diffs)),bootstrap95=np.quantile(boot,[.025,.975]).tolist(),paired_differences=diffs)
            contrasts.append(comparison)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf8')
    (out/'paired_contrasts.json').write_text(json.dumps(contrasts,indent=2),encoding='utf8')
    manifest.update(status='complete',runs=len(rows),elapsed_seconds=time.perf_counter()-started,
                    scenario_pairing='Task coordinates, hazard draws and radio draws identical within each seed across all 16 conditions',
                    scenario_hashes={str(k):v for k,v in identities.items()},
                    limits=['Ten development seeds; pointwise exploratory bootstrap intervals, no multiplicity-adjusted significance claims',
                            'Communication bundles discoveries and intentions; no isolation of each component',
                            'No-radio social_weight inactive with empty peer memory',
                            'Fixed loss identity and time; homogeneous skills',
                            'Kinematic, ideal beacon observations; no physical validation or trained policy'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,(coalition,hazard) in zip(axes.flat,product([1,2],[0.,.02])):
        group=[r for r in contrasts if r['factor']=='communication' and r['other_factors']['coalition']==coalition and r['other_factors']['hazard_rate']==hazard]
        for index,r in enumerate(group):
            m=r['metrics']['rescued_fraction']; lo,hi=m['bootstrap95']
            ax.errorbar(index,m['mean'],yerr=[[m['mean']-lo],[hi-m['mean']]],fmt='o',capsize=5)
        ax.axhline(0,color='gray',lw=.8)
        ax.set(xticks=[0,1],xticklabels=['No scheduled loss','Scheduled loss'],ylabel='Radio - no radio: rescued fraction',title=f'Coalition={coalition}, hazard rate={hazard}')
    fig.suptitle('10 paired development seeds | pointwise bootstrap 95% intervals | one fixed heuristic')
    fig.savefig(out/'communication_effect.png',dpi=150)
    plt.close(fig)
    print(json.dumps({'status':'complete','runs':len(rows),'seconds':manifest['elapsed_seconds']}))


if __name__=='__main__': main()
