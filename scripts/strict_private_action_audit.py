"""Single-decision interventions, matched state and policy tie-breaking.

Use first cleaning decision for each actor within a predeclared 480s window.
Compare CLEAN with WORK once; all subsequent decisions use the same frozen Q.
No selection for positive contribution. Record nonobserved actors explicitly.
"""
import copy
import json
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config,World,actions,IDLE,CLEAN,WORK

ROOT=Path('examples/strict_private_action_v1')


def branch(start,q,rng_state,first,actor):
    w=copy.deepcopy(start)
    rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(rng_state)
    total=np.zeros(w.cfg.agents);discounted=total.copy();checkpoints={}
    for t in range(3840):
        _,a=actions(q,w,rng)
        if t==0:a[actor]=first
        r=w.step(a);total+=r;discounted+=(.99**t)*r
        if t+1 in (96,960,3840):
            checkpoints[t+1]=dict(material=total.tolist(),discounted=discounted.tolist())
    return checkpoints


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(training_seeds=[1001,1002,1003],world_seeds=[2400000,2400001,2400002],
                  checkpoint=30000,agents=6,collection_seconds=480,horizons=[96,960,3840],
                  intervention='CLEAN versus WORK for one decision only',
                  selection='first chosen CLEAN per actor within window; absent actors reported',
                  gamma=.99,partners='frozen learned policies',no_social_reward=True)
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    cases=[];missing=[]
    for seed in protocol['training_seeds']:
        q=np.load(Path('examples/strict_private_v1')/f'n6_options_seed{seed}.npy')
        for world_seed in protocol['world_seeds']:
            w=World(Config(agents=6),world_seed);rng=np.random.default_rng(world_seed+800000);seen=set()
            for t in range(480):
                state=copy.deepcopy(rng.bit_generator.state)
                _,a=actions(q,w,rng)
                for i in np.flatnonzero((w.phase==IDLE)&(a==CLEAN)):
                    i=int(i)
                    if i in seen:continue
                    seen.add(i)
                    yes=branch(w,q,state,CLEAN,i);no=branch(w,q,state,WORK,i)
                    results={}
                    for horizon in protocol['horizons']:
                        delta=np.array(yes[horizon]['material'])-no[horizon]['material']
                        dd=np.array(yes[horizon]['discounted'])-no[horizon]['discounted']
                        results[horizon]=dict(own=float(delta[i]),others=float(delta.sum()-delta[i]),
                                              discounted_own=float(dd[i]),discounted_others=float(dd.sum()-dd[i]))
                    cases.append(dict(seed=seed,world_seed=world_seed,actor=i,time=t,dirt=w.dirt.tolist(),
                                      clean=yes,work=no,difference=results))
                w.step(a)
            missing.append(dict(seed=seed,world_seed=world_seed,actors=sorted(set(range(6))-seen)))
            (ROOT/'results.json').write_text(json.dumps(dict(cases=cases,missing=missing),indent=2))
            print(seed,world_seed,'actors examined',len(seen),flush=True)


if __name__=='__main__':main()
