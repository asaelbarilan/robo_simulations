"""Pinned-history continuation and self-service capability control."""
import numpy as np
from .directed_history import Memory
from .directed_facility import DirectedWorld,choose,future,keys_and_values,WAIT
from .persistent_facility import IDLE


def train(agents,seed,selection,history,steps=240000,allow_self=False):
    w=DirectedWorld(agents,seed,allow_self);mem=Memory(agents,history)
    q=np.zeros((agents,12 if history else 1,7,3,4,2,3));rng=np.random.default_rng(seed+900000)
    keys=[None]*agents;contexts=np.zeros(agents,dtype=int);acc=np.zeros(agents);discount=np.ones(agents);curve=[];checkpoints={}
    for t in range(steps):
        a=np.full(agents,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):
            c=mem.context(w,i);contexts[i]=c
            a[i],keys[i]=choose(q[:,c],w,i,rng,selection,max(.05,.6-.55*t/24000))
            mem.start(w,i,a[i]);acc[i]=0;discount[i]=1
        r=w.step(a);acc+=discount*r;discount*=.99
        for i in np.flatnonzero(w.phase==IDLE):
            key=(i,contexts[i],*keys[i]);c=mem.context(w,i)
            q[key]+=.08*(acc[i]+discount[i]*future(q[:,c],w,i,selection)-q[key])
        if (t+1)%500==0:curve.append(w.metrics())
        if t+1 in (120000,240000):checkpoints[t+1]=q.copy()
    return q,curve,checkpoints


def rollout(q,seed,selection,history,seconds=3840,allow_self=False):
    n=len(q);w=DirectedWorld(n,seed,allow_self);mem=Memory(n,history);rng=np.random.default_rng(seed+800000)
    counts=np.zeros((n,8),dtype=int);events=[]
    for _ in range(seconds):
        a=np.full(n,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):
            c=mem.context(w,i);a[i],_=choose(q[:,c],w,i,rng,selection)
            blocked=w.dirt[i]>=6;counts[i,int(blocked)]+=1
            counts[i,(2 if a[i]>=2 else (4 if a[i]==0 else 6))+int(blocked)]+=1
            if a[i]>=2:
                _,v,actions=keys_and_values(q[:,c],w,i)
                sv=float(v[2:].mean()) if selection=='random' else float(v[np.flatnonzero(actions==a[i])[0]])
                margin=sv-max(float(v[0]),float(v[1]))
                events.append(dict(time=w.time,actor=int(i),recipient=int(a[i]-2),own_load=float(w.dirt[i]),recipient_load=float(w.dirt[a[i]-2]),context=c,work_feasible=not bool(blocked),self_service=bool(a[i]-2==i),margin=margin,strict=margin>1e-8))
            mem.start(w,i,a[i])
        w.step(a)
    return dict(metrics=w.metrics(),counts=counts.tolist(),events=events)
