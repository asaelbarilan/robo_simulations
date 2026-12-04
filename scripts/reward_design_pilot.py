from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,time
import numpy as np
from uavsim import reward_design,ball_relay,ball_learning,ball_optimization
from uavsim.core import kinematics
from uavsim.ball_relay import BallConfig
from uavsim.ball_optimization import train
from uavsim.ball_learning import rollout
from uavsim.reward_design import design


def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2),encoding='utf8');temp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    modules=(reward_design,ball_relay,ball_learning,ball_optimization,kinematics)
    hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}
    spec=dict(seeds=[411,412,413],budgets=[6,18],outer_steps=4,inner_episodes=200,final_episodes=600,
        total_training_episodes_design=2200,extra_validation_episodes_design=160,test_seeds=list(range(1030000,1030050)),
        initial_alpha=.5,delta=.25,rate=.2,outer_fitness='mean team material return / 10',source_hashes=hashes)
    manifest=a.out/'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=spec:raise ValueError('Protocol mismatch')
    else:save(manifest,spec)
    for budget in spec['budgets']:
        cfg=BallConfig(movement_budget=budget)
        for seed in spec['seeds']:
            key=f'budget{budget}_seed{seed}';outer_path=a.out/(key+'_design.json')
            if outer_path.exists():
                d=json.loads(outer_path.read_text())
                if d['protocol']!=spec:raise ValueError('Design provenance mismatch')
                alpha=d['alpha']
            else:
                start=time.time();alpha,history=design(cfg,seed)
                save(outer_path,dict(protocol=spec,config=asdict(cfg),seed=seed,alpha=alpha,history=history,seconds=time.time()-start))
                print(key,'learned alpha',round(alpha,4),flush=True)
            conditions=[('learned',alpha,600)]+[(f'fixed{v:g}_{episodes}',v,episodes) for v in (0.,.5,1.) for episodes in (600,2200)]
            for name,value,episodes in conditions:
                path=a.out/(key+'_'+name+'.json')
                if path.exists():
                    d=json.loads(path.read_text())
                    if d['protocol']!=spec or d['alpha']!=value or not path.with_suffix('.npz').exists():raise ValueError('Final model mismatch')
                    continue
                q,b,curve=train(cfg,value,seed+50000,episodes=episodes,optimizer='adam')
                evaluations={mode:[rollout(cfg,q,s,greedy=(mode=='greedy'))[0].metrics() for s in spec['test_seeds']]
                             for mode in ('stochastic','greedy')}
                np.savez(path.with_suffix('.npz'),logits=q,baseline=b)
                save(path,dict(protocol=spec,config=asdict(cfg),seed=seed,condition=name,alpha=value,
                    episodes=episodes,curve=curve,evaluations=evaluations))
                print(key,name,'sampled return',round(float(np.mean([r['team_return'] for r in evaluations['stochastic']])),3),flush=True)
    save(a.out/'complete.json',dict(designs=6,final_models=42,protocol=spec))


if __name__=='__main__':main()
