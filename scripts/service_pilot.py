"""Reproducible exploratory pilot; CPU only. See docs/service_pilot_protocol.md."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import hashlib,json,time
import numpy as np
from uavsim.service_game import ServiceConfig,ServiceWorld,train,rollout


def reference(cfg):
    w=ServiceWorld(cfg,910000)
    while w.round<cfg.rounds:
        a=np.zeros(cfg.agents,dtype=int)
        if cfg.task=='private': a[:]=1 if w.round%2==0 else 0
        elif cfg.task in ('public','neighbor'):
            if cfg.task=='public': a[w.round%cfg.agents]=1 if w.round%2==0 else 0
            else: a[:]=1 if w.round%2==0 else 0
        w.step(a)
    return w.metrics()


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=600)
    p.add_argument('--agents',type=int,nargs='+',default=[3,6,10])
    p.add_argument('--train-seeds',type=int,nargs='+',default=[71,72,73])
    p.add_argument('--tasks',nargs='+',default=['public','private','neighbor','unnecessary'])
    p.add_argument('--eval-count',type=int,default=20)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    source=Path(__import__('uavsim.service_game',fromlist=['x']).__file__)
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    prior_manifest=args.out/'manifest.json'
    prior=json.loads(prior_manifest.read_text()) if prior_manifest.exists() else {}
    started=time.time();records=[]
    for task in args.tasks:
        for n in args.agents:
            cfg=ServiceConfig(agents=n,task=task)
            for alpha in (0.,.5,1.):
                for seed in args.train_seeds:
                    key=f'{task}_n{n}_alpha{alpha:g}_seed{seed}'
                    path=args.out/(key+'.json')
                    if path.exists():
                        old=json.loads(path.read_text())
                        expected_seeds=list(range(910000,910000+args.eval_count))
                        if (old['config']!=asdict(cfg) or old['episodes']!=args.episodes
                            or old['alpha']!=alpha or old['train_seed']!=seed
                            or [r['seed'] for r in old['evaluation']]!=expected_seeds
                            or old.get('source_sha256',prior.get('source_sha256'))!=source_hash):
                            raise ValueError(f'Existing result does not match this run: {path}; use a new output directory')
                        checkpoint=np.load(args.out/(key+'.npy'))
                        if checkpoint.shape!=(n,(cfg.rounds+1)*18,2) or not np.isfinite(checkpoint).all():
                            raise ValueError(f'Invalid checkpoint: {key}')
                        records.append(old);continue
                    q,curve=train(cfg,alpha,seed,args.episodes)
                    np.save(args.out/(key+'.npy'),q)
                    runs=[];disabled=[];interventions=[]
                    for es in range(910000,910000+args.eval_count):
                        w,_=rollout(cfg,q,es);runs.append(w.metrics())
                        d,_=rollout(replace(cfg,service_enabled=False),q,es);disabled.append(d.metrics())
                    # Predeclared first held-out seed; each drone prevented from helping.
                    for i in range(n):
                        cf,_=rollout(cfg,q,910000,override_agent=i)
                        delta=np.array(runs[0]['material'])-cf.total
                        interventions.append(dict(agent=i,own_delta=float(delta[i]),
                            others_delta=float(delta.sum()-delta[i]),counterfactual=cf.metrics()))
                    result=dict(key=key,config=asdict(cfg),alpha=alpha,train_seed=seed,
                        source_sha256=source_hash,
                        episodes=args.episodes,curve=curve,evaluation=runs,service_disabled=disabled,
                        interventions=interventions,scripted_feasible_reference=reference(cfg))
                    path.write_text(json.dumps(result,indent=2),encoding='utf8');records.append(result)
                    print(key,'mean=',round(np.mean([r['team_return'] for r in runs]),3),flush=True)
    manifest=dict(algorithm='independent tabular Q learning',alpha_learned=False,
        episodes=args.episodes,train_seeds=args.train_seeds,evaluation_seeds=list(range(910000,910000+args.eval_count)),
        source_sha256=source_hash,seconds=time.time()-started,
        runs=len(records),records=[r['key'] for r in records],status='exploratory screening, not confirmatory')
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')

if __name__=='__main__':main()
