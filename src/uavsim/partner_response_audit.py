"""Matched one-action intervention with learned or frozen partner updates.

Focal Q never updates; all actors use epsilon=.05 in both branches. Partner
updates use their own material reward only. This is a simulator causal probe,
not an implemented opponent-learning model or a training reciprocity rule.
"""
import numpy as np
from .persistent_facility import World,IDLE,WAIT
from .private_local_history import History


def branch(cfg,initial_q,world_seed,actor,first_action,partners_learn,steps=10000):
    q=np.array(initial_q,dtype=float,copy=True);n=cfg.agents
    mask=np.arange(n)!=actor if partners_learn else np.zeros(n,dtype=bool)
    w=World(cfg,world_seed);mem=History(n,True);rng=np.random.default_rng(world_seed+800000)
    ss=np.zeros(n,dtype=int);aa=ss.copy();acc=np.zeros(n);discount=np.ones(n)
    total_discounted=np.zeros(n);records={};initial_reward=None
    for t in range(steps):
        ready=w.phase==IDLE;obs=w.observations(False);s=mem.encode(obs)
        a=np.argmax(q[np.arange(n),s]+rng.uniform(0,1e-9,(n,3)),axis=1)
        explore=rng.random(n)<.05;a[explore]=rng.integers(0,3,explore.sum());a[~ready]=WAIT
        if t==0:a[actor]=first_action
        ss[ready]=s[ready];aa[ready]=a[ready];acc[ready]=0;discount[ready]=1
        mem.start(ready,obs,a);r=w.step(a)
        if t==0:initial_reward=r.tolist()
        acc+=discount*r;discount*=.99;total_discounted+=(.99**t)*r
        ns=mem.encode(w.observations(False))
        for i in np.flatnonzero((w.phase==IDLE)&mask):
            key=(i,ss[i],aa[i]);q[key]+=.08*(acc[i]+discount[i]*q[i,ns[i]].max()-q[key])
        if t+1 in (1,100,1000,10000) or t+1==steps:
            records[t+1]=dict(**w.metrics(),discounted_material=total_discounted.tolist())
    np.testing.assert_array_equal(q[~mask],initial_q[~mask])
    return q,dict(initial_reward=initial_reward,records=records)
