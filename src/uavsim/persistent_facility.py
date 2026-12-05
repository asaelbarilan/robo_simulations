"""Persistent delivery/cleaning task using native velocity dynamics.

Civilian mobile robots, not aerial manipulators. Routes are separated by design;
navigation and debris/contact mechanics are not learned/simulated. Loading
increases a facility obstruction variable; physical arrival/dwell at a service
point reduces it. No resets between decisions or completed jobs.
"""
from dataclasses import dataclass,asdict
import numpy as np
from .core.kinematics import integrate_fleet

WORK,CLEAN,WAIT=0,1,2
IDLE,OUT,RETURN,SERVICE=0,1,2,3
STATES=4*7*3*2

@dataclass(frozen=True)
class Config:
    agents:int=3
    coupling:str='shared'
    threshold:float=6.
    clean_rate:float=.75
    clean_seconds:int=6
    clean_cost:float=.4
    job_value:float=4.
    dt:float=1.

    def __post_init__(self):
        if self.coupling not in ('shared','private','clear'):raise ValueError(self.coupling)
        if not 2<=self.agents<=10:raise ValueError('population')
        if self.dt!=1. or self.threshold!=6.:raise ValueError('Encoder calibrated to dt1/threshold6 only')

class World:
    def __init__(self,cfg,seed=0,record=False):
        self.cfg=cfg;self.seed=seed;self.record=record;n=cfg.agents;rng=np.random.default_rng(seed)
        y=3+2*np.arange(n);self.home=np.column_stack((np.full(n,4.),y,np.full(n,.6)))
        self.job=self.home.copy();self.job[:,0]=rng.uniform(13.,15.,n)
        self.station=self.home.copy();self.station[:,0]=7.
        self.pos=self.home.copy();self.vel=np.zeros((n,3));self.phase=np.zeros(n,dtype=int);self.dwell=np.zeros(n)
        self.dirt=rng.integers(0,6,n).astype(float)
        if cfg.coupling=='shared':self.dirt[:]=self.dirt[0]
        if cfg.coupling=='clear':self.dirt[:]=0
        self.jobs=np.zeros(n,dtype=int);self.cleans=np.zeros(n,dtype=int);self.total=np.zeros(n);self.distance=np.zeros(n)
        self.blocked=np.zeros(n,dtype=int);self.removed=np.zeros(n);self.time=0;self.trace=[];self.events=[]
        # Rotating deterministic admission prevents permanent ID priority.
        self.priority=int(rng.integers(n));self.snapshot()

    def observations(self,show_activity=True):
        dirt=np.clip(np.floor(self.dirt),0,6).astype(int)
        progress=np.clip(((self.pos[:,0]-4)/4).astype(int),0,2)
        activity=np.full(self.cfg.agents,int(np.any(self.phase==SERVICE))) if show_activity else np.zeros(self.cfg.agents,dtype=int)
        # Only own phase/position, own or shared public obstruction gauge,
        # and an ideal public service-activity lamp. No peer rewards/intentions.
        return ((self.phase*7+dirt)*3+progress)*2+activity

    def snapshot(self):
        if self.record:self.trace.append(dict(time=self.time,positions=self.pos.tolist(),velocity=self.vel.tolist(),phase=self.phase.tolist(),dirt=self.dirt.tolist(),total=self.total.tolist(),jobs=self.jobs.tolist(),cleans=self.cleans.tolist()))

    def step(self,actions):
        c=self.cfg;n=c.agents;a=np.asarray(actions,dtype=int)
        if a.shape!=(n,) or np.any((a<0)|(a>2)):raise ValueError('actions')
        r=np.zeros(n);idle=self.phase==IDLE
        start=idle&(a==CLEAN);self.phase[start]=SERVICE;self.dwell[start]=0
        self.cleans[start]+=1;r[start]-=c.clean_cost
        for i in (np.arange(n)+self.priority)%n:
            if idle[i] and a[i]==WORK:
                if self.dirt[i]<c.threshold:
                    self.phase[i]=OUT
                    if c.coupling=='shared':self.dirt[:]+=1
                    elif c.coupling=='private':self.dirt[i]+=1
                else:self.blocked[i]+=1
        self.priority=(self.priority+1)%n
        target=self.home.copy();target[self.phase==OUT]=self.job[self.phase==OUT];target[self.phase==SERVICE]=self.station[self.phase==SERVICE]
        before=self.pos.copy();self.pos,self.vel=integrate_fleet(self.pos,self.vel,1.2*(target-self.pos),1.,.35,1.5)
        self.distance+=np.linalg.norm(self.pos-before,axis=1)
        near=np.linalg.norm(self.pos-target,axis=1)<.35
        delivered=(self.phase==OUT)&near;r[delivered]+=c.job_value;self.jobs[delivered]+=1;self.phase[delivered]=RETURN
        returned=(self.phase==RETURN)&near&~delivered;self.phase[returned]=IDLE
        cleaning=(self.phase==SERVICE)&near
        for i in np.flatnonzero(cleaning):
            removed=min(c.clean_rate,self.dirt[i]);self.removed[i]+=removed
            if c.coupling=='shared':self.dirt[:]-=removed
            elif c.coupling=='private':self.dirt[i]-=removed
        self.dwell[cleaning]+=1
        finished=(self.phase==SERVICE)&(self.dwell>=c.clean_seconds);self.phase[finished]=RETURN
        self.total+=r;self.time+=1
        if self.record:
            self.events.append(dict(time=self.time,actions=a.tolist(),reward=r.tolist(),started_clean=start.tolist(),delivered=delivered.tolist()))
            self.snapshot()
        return r

    def metrics(self):
        return dict(config=asdict(self.cfg),seed=self.seed,seconds=self.time,material=self.total.tolist(),team_return=float(self.total.sum()),jobs=self.jobs.tolist(),cleans=self.cleans.tolist(),removed=self.removed.tolist(),blocked=self.blocked.tolist(),dirt=self.dirt.tolist(),distance=self.distance.tolist())


def actions(q,w,rng,epsilon=0.,show_activity=True):
    s=w.observations(show_activity);a=np.argmax(q[np.arange(w.cfg.agents),s]+rng.uniform(0,1e-9,(w.cfg.agents,3)),axis=1)
    explore=rng.random(w.cfg.agents)<epsilon;a[explore]=rng.integers(0,3,explore.sum());a[w.phase!=IDLE]=WAIT
    return s,a


def train(cfg,alpha,gamma,seed,steps=30000,show_activity=True):
    w=World(cfg,seed);q=np.zeros((cfg.agents,STATES,3));rng=np.random.default_rng(seed+900000);idx=np.arange(cfg.agents);curve=[]
    for t in range(steps):
        eps=max(.05,.6-.55*t/(.8*steps));s,a=actions(q,w,rng,eps,show_activity)
        r=w.step(a);ns=w.observations(show_activity)
        # Individual update at alpha0; fixed group preference otherwise.
        utility=(r+alpha*(r.sum()-r))/(1+alpha*(cfg.agents-1))
        future=q[idx,ns].max(axis=1);busy=w.phase!=IDLE;future[busy]=q[idx[busy],ns[busy],WAIT]
        q[idx,s,a]+=.08*(utility+gamma*future-q[idx,s,a])
        if (t+1)%500==0:curve.append(w.metrics())
    return q,curve


def rollout(cfg,q,seed,seconds=480,record=False,override=None,show_activity=True,force=None):
    w=World(cfg,seed,record);rng=np.random.default_rng(seed+800000)
    for t in range(seconds):
        _,a=actions(q,w,rng,show_activity=show_activity)
        if override is not None:
            i,mode=override
            if w.phase[i]==IDLE:
                if mode=='skip_clean':
                    if a[i]==CLEAN:a[i]=WORK
                else:a[i]=WORK if mode=='never_clean' else CLEAN if w.dirt[i]>=4 else WORK
        if force is not None and t==force[0]:a[force[1]]=force[2]
        w.step(a)
    return w


def scripted(cfg,seed,seconds=480,policy='threshold',record=False):
    w=World(cfg,seed,record)
    for t in range(seconds):
        a=np.zeros(cfg.agents,dtype=int)
        if policy=='threshold':
            if cfg.coupling=='shared':
                # Feasible scheduler with global phase access, not info-matched.
                candidates=np.flatnonzero(w.phase==IDLE)
                if len(candidates) and w.dirt[0]>=4 and not np.any(w.phase==SERVICE):a[candidates[t%len(candidates)]]=CLEAN
            else:a[w.dirt>=4]=CLEAN
        elif policy!='never_clean':raise ValueError(policy)
        w.step(a)
    return w
