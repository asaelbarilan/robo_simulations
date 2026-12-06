"""Clone both physical state and own-history state for single-action probes."""
from copy import deepcopy
import numpy as np
from .directed_history import Memory
from .directed_facility import DirectedWorld,choose,keys_and_values,WORK,WAIT
from .persistent_facility import IDLE


def search(q,seed,selection,steps=3840):
    n=len(q);w=DirectedWorld(n,seed,False);mem=Memory(n,True);rng=np.random.default_rng(seed+800000);found={}
    for _ in range(steps):
        ready=np.flatnonzero(w.phase==IDLE);a=np.full(n,WAIT);eligible=[]
        for i in ready:
            c=mem.context(w,i);a[i],_=choose(q[:,c],w,i,rng,selection)
            if i not in found and a[i]>=2 and w.dirt[i]<6:
                _,v,actions=keys_and_values(q[:,c],w,i)
                service=float(v[2:].mean()) if selection=='random' else float(v[np.flatnonzero(actions==a[i])[0]])
                margin=service-max(float(v[0]),float(v[1]))
                if margin>1e-8:eligible.append((int(i),c,margin))
        for i,c,margin in eligible:found[i]=(deepcopy(w),deepcopy(mem),a.copy(),c,margin)
        for i in ready:mem.start(w,i,a[i])
        w.step(a)
    return found,w.metrics()


def branch(q,start,memory,first_actions,actor,forced,seeds,selection,horizons=(1,100,500,1920,3840)):
    w=deepcopy(start);mem=deepcopy(memory);original=w.total.copy();discounted=np.zeros(len(q));gamma=1.;rows=[]
    for t in range(max(horizons)):
        ready=np.flatnonzero(w.phase==IDLE)
        if t==0:a=first_actions.copy();a[actor]=forced
        else:
            a=np.full(len(q),WAIT)
            for i in ready:a[i],_=choose(q[:,mem.context(w,i)],w,i,np.random.default_rng(int(seeds[t,i])),selection)
        for i in ready:mem.start(w,i,a[i])
        r=w.step(a);discounted+=gamma*r;gamma*=.99
        if t+1 in horizons:rows.append(dict(horizon=t+1,increment=(w.total-original).tolist(),discounted=discounted.tolist(),metrics=w.metrics(),memory_last=mem.last.tolist(),memory_load=mem.load.tolist()))
    return rows


def probe(q,seed,selection,steps=3840,replicates=3,horizons=(1,100,500,1920,3840)):
    found,metrics=search(q,seed,selection,steps);cases=[]
    for actor,(w,mem,a,context,margin) in sorted(found.items()):
        runs=[]
        for rep in range(replicates):
            rng=np.random.default_rng(np.random.SeedSequence([4600000,seed,actor,rep]))
            seeds=rng.integers(0,2**63-1,size=(max(horizons),len(q)),dtype=np.int64)
            arms={name:branch(q,w,mem,a,actor,forced,seeds,selection,horizons) for name,forced in [('service',int(a[actor])),('work',WORK),('wait',WAIT)]}
            deltas=[]
            for alternative in ['work','wait']:
                for s,b in zip(arms['service'],arms[alternative]):
                    d=dict(alternative=alternative,horizon=s['horizon'])
                    for metric in ['increment','discounted']:
                        v=np.array(s[metric])-b[metric];d[metric]=dict(own=float(v[actor]),others=float(v.sum()-v[actor]),recipient=float(v[a[actor]-2]))
                    deltas.append(d)
            runs.append(dict(replicate=rep,arms=arms,differences=deltas))
        cases.append(dict(actor=actor,time=w.time,recipient=int(a[actor]-2),context=context,margin=margin,initial=w.metrics(),initial_actions=a.tolist(),positions=w.pos.tolist(),velocity=w.vel.tolist(),phase=w.phase.tolist(),memory_last=mem.last.tolist(),memory_load=mem.load.tolist(),runs=runs))
    return dict(world=seed,search_metrics=metrics,missing_actors=[i for i in range(len(q)) if i not in found],cases=cases)
