"""Matched-state, single-action interventions in frozen learned policies."""
from copy import deepcopy
import numpy as np
from .directed_facility import DirectedWorld,choose,WORK,WAIT
from .persistent_facility import IDLE


def first_service(q,seed,selection,actor,search_steps=1920):
    w=DirectedWorld(len(q),seed,False);rng=np.random.default_rng(seed+800000)
    for _ in range(search_steps):
        a=np.full(len(q),WAIT)
        for i in np.flatnonzero(w.phase==IDLE):a[i],_=choose(q,w,i,rng,selection)
        if w.phase[actor]==IDLE and a[actor]>=2:return w,a
        w.step(a)
    return None


def branch(q,start,first_actions,actor,forced,seeds,selection,horizons=(1,100,500,1920,3840)):
    w=deepcopy(start);original=w.total.copy();discounted=np.zeros(len(q));gamma=1.;rows=[]
    for t in range(max(horizons)):
        if t==0:
            a=first_actions.copy();a[actor]=forced
        else:
            a=np.full(len(q),WAIT)
            for i in np.flatnonzero(w.phase==IDLE):
                a[i],_=choose(q,w,i,np.random.default_rng(int(seeds[t,i])),selection)
        r=w.step(a);discounted+=gamma*r;gamma*=.99
        if t+1 in horizons:rows.append(dict(horizon=t+1,increment=(w.total-original).tolist(),discounted=discounted.tolist(),metrics=w.metrics()))
    return rows


def probe(q,seed,selection,actor,search_steps=1920,horizons=(1,100,500,1920,3840)):
    found=first_service(q,seed,selection,actor,search_steps)
    if found is None:return dict(world=seed,found=False)
    w,a=found;target=int(a[actor]-2)
    seeds=np.random.default_rng(seed+4200000+actor*100).integers(0,2**63-1,size=(max(horizons),len(q)),dtype=np.int64)
    arms={name:branch(q,w,a,actor,forced,seeds,selection,horizons) for name,forced in [('service',int(a[actor])),('work',WORK),('wait',WAIT)]}
    differences=[]
    for alternative in ['work','wait']:
        for service,other in zip(arms['service'],arms[alternative]):
            entry=dict(alternative=alternative,horizon=service['horizon'])
            for metric in ['increment','discounted']:
                d=np.array(service[metric])-other[metric]
                entry[metric]=dict(own=float(d[actor]),others=float(d.sum()-d[actor]),recipient=float(d[target]))
            differences.append(entry)
    return dict(world=seed,found=True,time=w.time,target=target,initial_actions=a.tolist(),initial=w.metrics(),arms=arms,differences=differences)
