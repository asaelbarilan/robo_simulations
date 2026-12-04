"""Frozen-policy stress evaluation with new seeds and predetermined agent losses."""
from pathlib import Path
from dataclasses import replace
import argparse,hashlib,json
import numpy as np
from uavsim.service_game import ServiceConfig,rollout


def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoints',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for task in ('public','private','neighbor','unnecessary'):
        for alpha in (0,.5,1):
            for ts in (71,72,73):
                key=f'{task}_n6_alpha{alpha:g}_seed{ts}'
                cp=args.checkpoints/(key+'.npy')
                if not cp.exists():
                    print('Not yet available:',key,flush=True);continue
                q=np.load(cp);cfg=ServiceConfig(agents=6,task=task)
                checkpoint_hash=hashlib.sha256(cp.read_bytes()).hexdigest()
                path=args.out/(key+'.json')
                if path.exists():
                    old=json.loads(path.read_text());assert old['checkpoint_sha256']==checkpoint_hash
                    rows.extend(old['rows']);continue
                result=[]
                for condition,agent in [('no_loss',None),('loss_0',0),('loss_5',5)]:
                    c=cfg if agent is None else replace(cfg,loss_agent=agent,loss_round=2)
                    runs=[]
                    for es in range(920000,920020):
                        w,_=rollout(c,q,es)
                        runs.append(dict(**w.metrics(),services_by_agent=w.services.tolist(),jobs_by_agent=w.jobs.tolist()))
                    result.append(dict(model=key,task=task,alpha=alpha,training_seed=ts,
                        condition=condition,mean=float(np.mean([v['team_return'] for v in runs])),runs=runs))
                path.write_text(json.dumps(dict(checkpoint_sha256=checkpoint_hash,rows=result),indent=2),encoding='utf8')
                rows.extend(result);print(key,[(r['condition'],round(r['mean'],2)) for r in result],flush=True)
    groups=[]
    for task in ('public','private','neighbor','unnecessary'):
        for alpha in (0,.5,1):
            for condition in ('no_loss','loss_0','loss_5'):
                selected=[r for r in rows if r['task']==task and r['alpha']==alpha and r['condition']==condition]
                if selected:groups.append(dict(task=task,alpha=alpha,condition=condition,
                    training_replications=len(selected),mean=float(np.mean([r['mean'] for r in selected])),
                    seed_means=[r['mean'] for r in selected]))
    (args.out/'summary.json').write_text(json.dumps(dict(status='complete' if len(rows)==108 else 'partial',
        checkpoint_count=len(rows)//3,evaluation_seeds=list(range(920000,920020)),groups=groups),indent=2),encoding='utf8')

if __name__=='__main__':main()
