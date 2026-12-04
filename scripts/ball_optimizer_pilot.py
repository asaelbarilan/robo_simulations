"""Run the prespecified V2 optimizer comparison without altering V1 outputs."""
from pathlib import Path
from dataclasses import asdict
import argparse, hashlib, json, time
import numpy as np
from uavsim import ball_relay, ball_learning, ball_optimization
from uavsim.core import kinematics
from uavsim.ball_relay import BallConfig, BallWorld
from uavsim.ball_learning import rollout, encode, local_mask, distribution
from uavsim.ball_optimization import train


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=600)
    p.add_argument('--eval-count',type=int,default=100)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (ball_relay,ball_learning,ball_optimization,kinematics)}
    spec=dict(episodes=a.episodes,eval_count=a.eval_count,eval_start=990000,
              seeds=[211,212,213],alphas=[0.,.5,1.],budgets=[6.,18.],
              optimizers=['sgd','adam'],learning_rate=.03,source_hashes=hashes)
    manifest=a.out/'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=spec:raise ValueError('Protocol mismatch; use a new output directory')
    else:manifest.write_text(json.dumps(spec,indent=2),encoding='utf8')
    for budget in spec['budgets']:
        cfg=BallConfig(movement_budget=budget)
        for alpha in spec['alphas']:
            for seed in spec['seeds']:
                for optimizer in spec['optimizers']:
                    key=f'budget{budget:g}_alpha{alpha:g}_seed{seed}_{optimizer}'
                    path=a.out/(key+'.json')
                    if path.exists():
                        saved=json.loads(path.read_text())
                        if saved['protocol']!=spec:raise ValueError('Checkpoint protocol mismatch')
                        with np.load(a.out/(key+'.npz')) as checkpoint:
                            if not np.isfinite(checkpoint['logits']).all():raise ValueError('Invalid checkpoint')
                        continue
                    started=time.time()
                    logits,baseline,curve=train(cfg,alpha,seed,a.episodes,optimizer=optimizer)
                    evaluations={}
                    for greedy in (True,False):
                        records=[]
                        for es in range(spec['eval_start'],spec['eval_start']+a.eval_count):
                            w,_=rollout(cfg,logits,es,greedy=greedy)
                            initial=BallWorld(cfg,es);i=initial.owner;o=initial.observations()[i]
                            prob,_=distribution(logits[i,encode(o)],local_mask(o),0.)
                            records.append(dict(**w.metrics(),initial_max_probability=float(prob.max())))
                        evaluations['greedy' if greedy else 'stochastic']=records
                    np.savez(a.out/(key+'.npz'),logits=logits,baseline=baseline)
                    data=dict(key=key,protocol=spec,config=asdict(cfg),alpha=alpha,seed=seed,
                              optimizer=optimizer,curve=curve,evaluations=evaluations,seconds=time.time()-started)
                    temp=path.with_suffix('.tmp')
                    temp.write_text(json.dumps(data,indent=2),encoding='utf8');temp.replace(path)
                    print(key,{k:round(float(np.mean([r['goal'] for r in v])),3)
                               for k,v in evaluations.items()},flush=True)
    (a.out/'complete.json').write_text(json.dumps(dict(models=36,protocol=spec),indent=2),encoding='utf8')


if __name__=='__main__':main()
