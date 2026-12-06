"""Enumerate all service decisions, with a feasible-work action counterfactual."""
from copy import deepcopy
import numpy as np
from .directed_facility import DirectedWorld,choose,WORK,WAIT
from .persistent_facility import IDLE
from .directed_action_probe import branch


def census(q,seed,selection,actor,steps=3840,horizons=(1,100,500,1920,3840)):
    n=len(q);w=DirectedWorld(n,seed,False);rng=np.random.default_rng(seed+800000)
    # per actor: feasible decisions, blocked decisions, feasible service,
    # blocked service, feasible work, blocked work, feasible wait, blocked wait.
    counts=np.zeros((n,8),dtype=int);events=[];first=None
    for _ in range(steps):
        a=np.full(n,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):
            a[i],_=choose(q,w,i,rng,selection)
            blocked=w.dirt[i]>=6;counts[i,int(blocked)]+=1
            column=2 if a[i]>=2 else (4 if a[i]==WORK else 6)
            counts[i,column+int(blocked)]+=1
            if a[i]>=2:
                j=int(a[i]-2)
                events.append(dict(time=w.time,actor=int(i),recipient=j,own_load=float(w.dirt[i]),recipient_load=float(w.dirt[j]),work_feasible=not bool(blocked)))
        if first is None and w.phase[actor]==IDLE and a[actor]>=2 and w.dirt[actor]<6:
            first=(deepcopy(w),a.copy())
        w.step(a)
    result=dict(world=seed,counts=counts.tolist(),events=events,metrics=w.metrics(),focal_feasible_event=False)
    if first is not None:
        start,a=first
        seeds=np.random.default_rng(seed+4300000+actor*100).integers(0,2**63-1,size=(max(horizons),n),dtype=np.int64)
        arms={name:branch(q,start,a,actor,forced,seeds,selection,horizons) for name,forced in [('service',int(a[actor])),('work',WORK),('wait',WAIT)]}
        deltas=[]
        for alternative in ['work','wait']:
            for s,b in zip(arms['service'],arms[alternative]):
                r=dict(alternative=alternative,horizon=s['horizon'])
                for metric in ['increment','discounted']:
                    d=np.array(s[metric])-b[metric];r[metric]=dict(own=float(d[actor]),others=float(d.sum()-d[actor]))
                deltas.append(r)
        result.update(focal_feasible_event=True,time=start.time,initial=start.metrics(),initial_actions=a.tolist(),arms=arms,differences=deltas)
    return result
