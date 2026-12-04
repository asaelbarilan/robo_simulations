"""Resume the pinned charging protocol with independent CPU worker processes.

Do not run alongside charging_pilot.py or a second coordinator for this output.
Statistical protocol and model files match the sequential runner exactly.
"""
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,hashlib,json,time
import numpy as np
from uavsim import charging_game,charging_learning,ball_learning,ball_optimization
from uavsim.core import kinematics
from uavsim.charging_game import ChargingConfig
from uavsim.charging_learning import train,rollout


def fit(task):
    root,spec,n,ports,alpha,seed=task;root=Path(root);cfg=ChargingConfig(agents=n,ports=ports)
    key=f'charging_n{n}_p{ports}_alpha{alpha:g}_seed{seed}';path=root/(key+'.json');started=time.time()
    q,b,curve=train(cfg,alpha,seed,spec['episodes'])
    evaluations={mode:[rollout(cfg,q,s,greedy=mode=='greedy')[0].metrics() for s in spec['evaluation_seeds']]
                 for mode in ('stochastic','greedy')}
    np.savez(path.with_suffix('.npz'),logits=q,baseline=b)
    data=dict(key=key,protocol=spec,config=asdict(cfg),alpha=alpha,seed=seed,curve=curve,
              evaluations=evaluations,seconds=time.time()-started)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2),encoding='utf8');temp.replace(path)
    return key,{k:round(float(np.mean([r['team_return'] for r in v])),2) for k,v in evaluations.items()}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError('Use1–4 CPU workers')
    spec=json.loads((a.root/'protocol.json').read_text())
    for module in (charging_game,charging_learning,ball_learning,ball_optimization,kinematics):
        path=Path(module.__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['source_hashes'][path.name]:raise ValueError('Pinned source mismatch')
    tasks=[];keys=[]
    for n in spec['agents']:
        for ports in (1,n):
            if not (a.root/f'references_n{n}_p{ports}.json').exists():raise ValueError('Run scripted references first')
            for alpha in spec['alphas']:
                for seed in spec['training_seeds']:
                    key=f'charging_n{n}_p{ports}_alpha{alpha:g}_seed{seed}';keys.append(key)
                    path=a.root/(key+'.json')
                    if path.exists():
                        d=json.loads(path.read_text())
                        if d['protocol']!=spec or len(d['curve'])!=spec['episodes']:raise ValueError('Checkpoint mismatch')
                        if d['config']!=asdict(ChargingConfig(agents=n,ports=ports)):raise ValueError('Config mismatch')
                        with np.load(path.with_suffix('.npz')) as ck:
                            if ck['logits'].shape!=(n,288,3) or not np.isfinite(ck['logits']).all():raise ValueError('Invalid checkpoint')
                    else:tasks.append((str(a.root.resolve()),spec,n,ports,alpha,seed))
    print('Completed',len(keys)-len(tasks),'remaining',len(tasks),'workers',a.workers,flush=True)
    start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(fit,t) for t in tasks]):print(*f.result(),flush=True)
    if any(not (a.root/(k+'.json')).exists() for k in keys):raise RuntimeError('Missing output')
    (a.root/'complete.json').write_text(json.dumps(dict(models=len(keys),protocol=spec),indent=2),encoding='utf8')
    (a.root/'parallel_execution.json').write_text(json.dumps(dict(workers=a.workers,resumed_models=len(keys)-len(tasks),new_models=len(tasks),seconds=time.time()-start,statistical_protocol_changed=False),indent=2),encoding='utf8')


if __name__=='__main__':main()
