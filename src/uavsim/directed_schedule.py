"""Schedule-control variant; legacy module remains pinned for earlier artifacts."""
import numpy as np
from .directed_facility import DirectedWorld,choose,future,WAIT
from .persistent_facility import IDLE


def train(initial_q,mask,seed,selection,steps=30000,epsilon=None):
    if epsilon is not None and not 0<=epsilon<=1:raise ValueError("epsilon")
    q=np.array(initial_q,dtype=float,copy=True);n=len(q)
    mask=np.asarray(mask,dtype=bool)
    if q.shape!=(n,7,3,4,2,3) or mask.shape!=(n,):raise ValueError('policy or mask shape')
    w=DirectedWorld(n,seed,False);rng=np.random.default_rng(seed+900000)
    keys=[None]*n;acc=np.zeros(n);discount=np.ones(n);curve=[]
    for t in range(steps):
        a=np.full(n,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):
            a[i],keys[i]=choose(q,w,i,rng,selection,max(.05,.6-.55*t/24000) if epsilon is None else epsilon)
            acc[i]=0;discount[i]=1
        r=w.step(a);acc+=discount*r;discount*=.99
        for i in np.flatnonzero((w.phase==IDLE)&mask):
            key=(i,*keys[i]);q[key]+=.08*(acc[i]+discount[i]*future(q,w,i,selection)-q[key])
        if (t+1)%500==0:curve.append(w.metrics())
    return q,curve
