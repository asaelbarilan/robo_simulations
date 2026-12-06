"""Learning-mask control with identical exploration schedules for all agents."""
import numpy as np
from .persistent_facility import World,STATES,IDLE,WAIT
from .private_local_history import History


def train(cfg,seed,initial_q,learning_mask,history=True,steps=30000):
    n=cfg.agents;q=np.array(initial_q,dtype=float,copy=True)
    mask=np.asarray(learning_mask,dtype=bool)
    if q.shape!=(n,STATES*(12 if history else 1),3) or mask.shape!=(n,):
        raise ValueError('policy or mask shape')
    w=World(cfg,seed);mem=History(n,history);rng=np.random.default_rng(seed+900000)
    ss=np.zeros(n,dtype=int);aa=ss.copy();acc=np.zeros(n);discount=np.ones(n);curve=[]
    for t in range(steps):
        ready=w.phase==IDLE;obs=w.observations(False);s=mem.encode(obs)
        a=np.argmax(q[np.arange(n),s]+rng.uniform(0,1e-9,(n,3)),axis=1)
        eps=max(.05,.6-.55*t/24000)
        explore=rng.random(n)<eps;a[explore]=rng.integers(0,3,explore.sum());a[~ready]=WAIT
        ss[ready]=s[ready];aa[ready]=a[ready];acc[ready]=0;discount[ready]=1
        mem.start(ready,obs,a)
        r=w.step(a);acc+=discount*r;discount*=.99
        ns=mem.encode(w.observations(False))
        for i in np.flatnonzero((w.phase==IDLE)&mask):
            key=(i,ss[i],aa[i]);q[key]+=.08*(acc[i]+discount[i]*q[i,ns[i]].max()-q[key])
        if (t+1)%500==0:curve.append(w.metrics())
    return q,curve
