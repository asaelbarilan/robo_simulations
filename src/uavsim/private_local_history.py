"""Own-action/resource-trend memory, independent personal-return option Q.

No partner identity, reward, intention or message enters the observation.
This is bounded local history, not an opponent model or learned altruism weight.
"""
import numpy as np
from .persistent_facility import World,STATES,IDLE,WAIT


class History:
    def __init__(self,n,enabled):
        self.enabled=enabled
        self.last_action=np.full(n,3,dtype=int)
        self.previous_dirt=np.zeros(n,dtype=int)

    def encode(self,observation):
        if not self.enabled:return observation.copy()
        dirt=(observation//6)%7
        trend=np.sign(dirt-self.previous_dirt).astype(int)+1
        trend[self.last_action==3]=1
        return observation*12+self.last_action*3+trend

    def start(self,ready,observation,action):
        self.previous_dirt[ready]=((observation//6)%7)[ready]
        self.last_action[ready]=action[ready]


def train(cfg,seed,history=True,steps=120000,show_activity=False):
    w=World(cfg,seed);n=cfg.agents;mem=History(n,history)
    q=np.zeros((n,STATES*(12 if history else 1),3))
    rng=np.random.default_rng(seed+900000)
    start_state=np.zeros(n,dtype=int);start_action=start_state.copy()
    acc=np.zeros(n);discount=np.ones(n);curve=[];checkpoints={}
    for t in range(steps):
        ready=w.phase==IDLE;obs=w.observations(show_activity);s=mem.encode(obs)
        a=np.argmax(q[np.arange(n),s]+rng.uniform(0,1e-9,(n,3)),axis=1)
        eps=max(.05,.6-.55*t/24000)
        explore=rng.random(n)<eps;a[explore]=rng.integers(0,3,explore.sum());a[~ready]=WAIT
        start_state[ready]=s[ready];start_action[ready]=a[ready];acc[ready]=0;discount[ready]=1
        mem.start(ready,obs,a)
        reward=w.step(a);acc+=discount*reward;discount*=.99
        ns=mem.encode(w.observations(show_activity))
        for i in np.flatnonzero(w.phase==IDLE):
            key=(i,start_state[i],start_action[i])
            q[key]+=.08*(acc[i]+discount[i]*q[i,ns[i]].max()-q[key])
        if (t+1)%500==0:curve.append(w.metrics())
        if t+1 in (30000,120000):checkpoints[t+1]=q.copy()
    return q,curve,checkpoints


def rollout(cfg,q,seed,history=True,seconds=1920,show_activity=False,override=None):
    w=World(cfg,seed);n=cfg.agents;mem=History(n,history);rng=np.random.default_rng(seed+800000)
    for t in range(seconds):
        ready=w.phase==IDLE;obs=w.observations(show_activity);s=mem.encode(obs)
        a=np.argmax(q[np.arange(n),s]+rng.uniform(0,1e-9,(n,3)),axis=1);a[~ready]=WAIT
        if override is not None and ready[override] and a[override]==1:a[override]=0
        mem.start(ready,obs,a);w.step(a)
    return w
