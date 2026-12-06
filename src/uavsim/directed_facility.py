"""Recipient-specific extension of native persistent logistics.

WORK=0, WAIT=1, SERVICE(j)=2+j. Public route gauges are ideal sensors.
Service reaches the recipient's station; no collision/manipulation simulation.
Self-service eligibility is a task constraint, not a social reward.
"""
import numpy as np
from .persistent_facility import Config,World,IDLE,SERVICE,CLEAN,WAIT as BASE_WAIT

WORK,WAIT=0,1


class DirectedWorld(World):
    def __init__(self,agents=6,seed=0,allow_self=False,record=False):
        self.allow_self=allow_self
        super().__init__(Config(agents=agents,coupling='private',clean_rate=0),seed,record=False)
        self.stations=self.station.copy();self.recipient=np.arange(agents)
        self.service_rate=.75;self.transfers=np.zeros((agents,agents))
        self.record=record;self.trace=[];self.events=[];self.snapshot()

    def step(self,actions):
        a=np.asarray(actions,dtype=int);n=self.cfg.agents
        if a.shape!=(n,) or np.any((a<0)|(a>=n+2)):raise ValueError('actions')
        idle=self.phase==IDLE;start=idle&(a>=2)
        if not self.allow_self and np.any(start&(a-2==np.arange(n))):raise ValueError('self service is ineligible')
        for i in np.flatnonzero(start):
            self.recipient[i]=a[i]-2;self.station[i]=self.stations[self.recipient[i]]
        servicing=(self.phase==SERVICE)|start
        mapped=np.where(a==WORK,WORK,np.where(a==WAIT,BASE_WAIT,CLEAN))
        # Base motion, delivery reward, service-start cost and dwell termination.
        recording=self.record;self.record=False
        r=super().step(mapped)
        near=np.linalg.norm(self.pos-self.station,axis=1)<.35
        # Service on the last dwell step also counts, even after phase becomes RETURN.
        for i in np.flatnonzero(servicing&near):
            j=self.recipient[i];removed=min(self.service_rate,self.dirt[j])
            self.dirt[j]-=removed;self.removed[i]+=removed;self.transfers[i,j]+=removed
        self.record=recording
        if recording:
            self.events.append(dict(time=self.time,actions=a.tolist(),reward=r.tolist(),recipient=self.recipient.tolist()))
            self.snapshot()
        return r

    def metrics(self):
        return dict(**super().metrics(),allow_self=self.allow_self,actual_service_rate=self.service_rate,
                    transfers=self.transfers.tolist(),task='recipient-specific route service')


def keys_and_values(q,w,i):
    own=int(np.clip(np.floor(w.dirt[i]),0,6));keys=[(own,0,0,0,0),(own,0,0,0,1)]
    eligible=[j for j in range(w.cfg.agents) if w.allow_self or j!=i]
    for j in eligible:
        need=min(2,int(w.dirt[j]//2));distance=min(3,int(np.linalg.norm(w.pos[i]-w.stations[j])//5))
        keys.append((own,need,distance,int(j==i),2))
    values=np.array([q[(i,*key)] for key in keys])
    return keys,values,np.array([WORK,WAIT]+[j+2 for j in eligible])


def choose(q,w,i,rng,selection,epsilon=0):
    keys,values,actions=keys_and_values(q,w,i)
    if selection=='learned':
        if rng.random()<epsilon:
            kind=int(rng.integers(3))
            index=kind if kind<2 else int(rng.integers(2,len(actions)))
        else:index=int(np.argmax(values+rng.uniform(0,1e-9,len(values))))
    elif selection=='random':
        # Decide whether to serve using the expected value of a uniformly random recipient.
        coarse=np.array([values[0],values[1],values[2:].mean()])
        kind=int(rng.integers(3)) if rng.random()<epsilon else int(np.argmax(coarse+rng.uniform(0,1e-9,3)))
        index=kind if kind<2 else int(rng.integers(2,len(actions)))
    else:raise ValueError(selection)
    return int(actions[index]),keys[index]


def future(q,w,i,selection):
    _,v,_=keys_and_values(q,w,i)
    return float(v.max() if selection=='learned' else max(v[0],v[1],v[2:].mean()))


def train(agents,seed,allow_self,selection,steps=30000):
    w=DirectedWorld(agents,seed,allow_self);q=np.zeros((agents,7,3,4,2,3));rng=np.random.default_rng(seed+900000)
    keys=[None]*agents;acc=np.zeros(agents);discount=np.ones(agents);curve=[]
    for t in range(steps):
        a=np.full(agents,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):
            a[i],keys[i]=choose(q,w,i,rng,selection,max(.05,.6-.55*t/(.8*steps)))
            acc[i]=0;discount[i]=1
        r=w.step(a);acc+=discount*r;discount*=.99
        for i in np.flatnonzero(w.phase==IDLE):
            key=(i,*keys[i]);q[key]+=.08*(acc[i]+discount[i]*future(q,w,i,selection)-q[key])
        if (t+1)%500==0:curve.append(w.metrics())
    return q,curve


def rollout(q,seed,allow_self,selection,seconds=1920,record=False):
    n=len(q);w=DirectedWorld(n,seed,allow_self,record);rng=np.random.default_rng(seed+800000)
    for _ in range(seconds):
        a=np.full(n,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):a[i],_=choose(q,w,i,rng,selection)
        w.step(a)
    return w
