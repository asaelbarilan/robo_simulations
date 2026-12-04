"""Enumerate open-loop unilateral deviations; validate selected plans natively."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from uavsim.service_game import ServiceConfig,ServiceWorld,rollout


def noise_field(cfg,seed):
    rng=np.random.default_rng(seed+700000);out=[]
    for _ in range(cfg.rounds):
        out.append(rng.uniform(0,1e-10,(cfg.agents,2)))
        rng.random(cfg.agents) # same consumption as epsilon=0 rollout
    return np.asarray(out)


def evaluate_sequences(cfg,q,focal,seed=910000):
    if cfg.rounds>12 or cfg.seconds_per_round!=12 or cfg.dt!=.5 or cfg.loss_round!=-1:
        raise ValueError('Only bounded default-timing diagnostic supported')
    n=cfg.agents;count=1<<cfg.rounds
    plans=((np.arange(count)[:,None]>>np.arange(cfg.rounds)[None,:])&1).astype(int)
    power=np.full((count,n),2 if cfg.task=='unnecessary' else 0,dtype=int)
    last=np.zeros_like(power);totals=np.zeros((count,n));noise=noise_field(cfg,seed)
    for t in range(cfg.rounds):
        other=(power.sum(axis=1,keepdims=True)-power)/(n-1)
        bins=np.minimum(2,np.floor(other+1e-9).astype(int))
        obs=(((t*3+power)*3+bins)*2+last).astype(int)
        actions=(q[np.arange(n)[None,:],obs]+noise[t]).argmax(axis=2)
        actions[:,focal]=plans[:,t]
        service=actions==1
        if cfg.service_enabled:
            if cfg.task=='public':effect=service.sum(axis=1,keepdims=True)-service>0
            elif cfg.task=='private':effect=service
            elif cfg.task=='neighbor':effect=np.roll(service,1,axis=1)
            else:effect=np.zeros_like(service)
            power=np.where(effect,2,power)
        if cfg.task=='unnecessary':power[:]=2
        produced=(~service)&(power>0)
        totals+=cfg.job_value*produced-cfg.service_cost*service
        power=np.maximum(0,power-1);last=actions
    best=int(np.argmax(totals[:,focal]))
    return plans[best],totals[best]


def native_deviation(cfg,q,focal,plan,seed=910000):
    w=ServiceWorld(cfg,seed);noise=noise_field(cfg,seed)
    while w.round<cfg.rounds:
        obs=w.observations();a=(q[np.arange(cfg.agents),obs]+noise[w.round]).argmax(axis=1)
        a[focal]=plan[w.round];w.step(a)
    return w


def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoints',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();rows=[]
    for file in sorted(args.checkpoints.glob('*_n6_*_seed*.npy')):
        data=json.loads(file.with_suffix('.json').read_text());cfg=ServiceConfig(**data['config'])
        q=np.load(file);baseline,_=rollout(cfg,q,910000)
        for focal in range(cfg.agents):
            plan,values=evaluate_sequences(cfg,q,focal)
            native=native_deviation(cfg,q,focal,plan)
            np.testing.assert_allclose(native.total,values,atol=1e-9)
            actual_plan=[r['actions'][focal] for r in baseline.history]
            checked=native_deviation(cfg,q,focal,actual_plan)
            np.testing.assert_allclose(checked.total,baseline.total,atol=1e-9)
            gain=values[focal]-baseline.total[focal]
            assert gain>=-1e-8
            rows.append(dict(model=file.stem,task=cfg.task,alpha=data['alpha'],training_seed=data['train_seed'],
                checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),agent=focal,
                baseline_material=baseline.total.tolist(),best_open_loop_plan=plan.tolist(),
                deviation_material=values.tolist(),own_gain=float(gain),
                team_change=float(values.sum()-baseline.total.sum()),native_validation=True))
    args.out.write_text(json.dumps(dict(status='complete' if len(rows)==216 else 'partial',
        scope='Material open-loop deviations, NOT full policy best response or Nash certificate',
        evaluation_seed=910000,rows=rows),indent=2),encoding='utf8')
    print(json.dumps(dict(rows=len(rows),positive_gains=sum(r['own_gain']>1e-8 for r in rows))))

if __name__=='__main__':main()
