"""Civilian delivery with finite charging ports and native 3D motion options."""
from dataclasses import dataclass,asdict
import numpy as np
from .core.kinematics import integrate_fleet

WORK,CHARGE,WAIT=range(3)
STAGED,OUTBOUND,RETURNING,DOCKING,DOCKED=range(5)


@dataclass
class ChargingConfig:
    agents:int=3
    ports:int=1
    duration:float=90.
    dt:float=.2
    decision_seconds:float=2.
    capacity:float=12.
    charge_rate:float=.8
    flight_power:float=.08
    distance_energy:float=.03
    idle_power:float=.02
    energy_price:float=.1
    depletion_penalty:float=5.
    heterogeneous:bool=True
    peer_lamps:bool=True
    sensor_range:float=7.

    def __post_init__(self):
        if not 1<=self.agents<=20 or not 1<=self.ports<=self.agents:raise ValueError('Invalid fleet/ports')
        if min(self.duration,self.dt,self.decision_seconds,self.capacity,self.charge_rate,self.sensor_range)<=0:raise ValueError('Positive parameters required')
        if min(self.flight_power,self.distance_energy,self.idle_power,self.energy_price,self.depletion_penalty)<0:raise ValueError('Negative cost')
        for v in (self.duration,self.decision_seconds):
            if not np.isclose(v/self.dt,round(v/self.dt)):raise ValueError('Time must divide dt')


class ChargingWorld:
    def __init__(self,cfg=None,seed=0,record=False):
        self.cfg=cfg or ChargingConfig();self.seed=seed;self.record=record;c=self.cfg;n=c.agents
        rng=np.random.default_rng(seed);angles=np.arange(n)*2*np.pi/n
        order=rng.permutation(n);angles=angles[order]
        self.center=np.array([14.,14.,.6])
        self.staging=self.center+np.column_stack((3.5*np.cos(angles),3.5*np.sin(angles),np.zeros(n)))
        self.jobs=self.center+np.column_stack((11*np.cos(angles),11*np.sin(angles),np.full(n,2.4)))
        pa=np.arange(c.ports)*2*np.pi/c.ports
        self.pads=self.center+np.column_stack((1.2*np.cos(pa),1.2*np.sin(pa),np.zeros(c.ports)))
        self.pos=self.staging.copy();self.vel=np.zeros((n,3));self.phase=np.zeros(n,dtype=int)
        self.battery=rng.uniform(2.5,5.,n);self.initial_battery=self.battery.copy()
        self.values=np.where(order%2==0,8.,2.) if c.heterogeneous else np.full(n,4.)
        self.priority=rng.permutation(n);self.port_owner=np.full(c.ports,-1,dtype=int)
        self.alive=np.ones(n,dtype=bool);self.deliveries=np.zeros(n,dtype=int);self.total=np.zeros(n)
        self.consumed=np.zeros(n);self.received=np.zeros(n);self.distance=np.zeros(n)
        self.charge_time=np.zeros(n);self.blocked_time=np.zeros(n);self.actions=np.full(n,WAIT)
        self.time=0.;self.tick=0;self.done=False;self.events=[];self.trace=[];self.snapshot()

    def observations(self):
        result=[]
        for i in range(self.cfg.agents):
            seen=np.linalg.norm(self.pos-self.pos[i],axis=1)<=self.cfg.sensor_range
            peers=[dict(position=self.pos[j].copy(),low_battery=bool(self.battery[j]<.25*self.cfg.capacity) if self.cfg.peer_lamps else None)
                   for j in range(self.cfg.agents) if j!=i and seen[j] and self.alive[j]]
            result.append(dict(position=self.pos[i].copy(),battery=float(self.battery[i]),capacity=self.cfg.capacity,
                phase=int(self.phase[i]),alive=bool(self.alive[i]),job_value=float(self.values[i]),
                time=self.time,duration=self.cfg.duration,peers=peers,
                # The depot availability light is visible within the sensor range.
                free_ports=int(np.sum(self.port_owner<0)) if np.linalg.norm(self.pos[i]-self.center)<=self.cfg.sensor_range else None))
        return result

    def _release(self,i):
        self.port_owner[self.port_owner==i]=-1

    def step(self,actions):
        if self.done:raise RuntimeError('Episode finished')
        a=np.asarray(actions,dtype=int)
        if a.shape!=(self.cfg.agents,) or not np.isin(a,[WORK,CHARGE,WAIT]).all():raise ValueError('Invalid actions')
        self.actions=a.copy();before=self.total.copy();c=self.cfg
        for i in range(c.agents):
            if not self.alive[i] or self.phase[i] in (OUTBOUND,RETURNING,DOCKING):continue
            if a[i]==WORK:
                self._release(i);self.phase[i]=OUTBOUND
            elif a[i]==WAIT and self.phase[i]==DOCKED:
                self._release(i);self.phase[i]=RETURNING
        # Admission only resolves finite-port contention, with no utility access.
        for i in self.priority:
            if self.alive[i] and self.phase[i]==STAGED and a[i]==CHARGE:
                # No-contention control uses a dedicated port per agent. With
                # interchangeable ports, changing a peer's timing also changes
                # which physical pad another agent receives (a route confound).
                free=([i] if self.port_owner[i]<0 else []) if c.ports==c.agents else np.flatnonzero(self.port_owner<0)
                if len(free):
                    self.port_owner[free[0]]=i;self.phase[i]=DOCKING
                    self.events.append(dict(time=self.time,event='reserved',agent=int(i),port=int(free[0])))
        ticks=min(round(c.decision_seconds/c.dt),round(c.duration/c.dt)-self.tick)
        for _ in range(ticks):
            moving=self.alive & np.isin(self.phase,[OUTBOUND,RETURNING,DOCKING])
            targets=self.pos.copy()
            targets[self.phase==OUTBOUND]=self.jobs[self.phase==OUTBOUND]
            targets[self.phase==RETURNING]=self.staging[self.phase==RETURNING]
            for port,i in enumerate(self.port_owner):
                if i>=0 and self.phase[i]==DOCKING:targets[i]=self.pads[port]
            desired=2.*(targets-self.pos);desired[~moving]=0
            old=self.pos.copy()
            p,v=integrate_fleet(self.pos,self.vel,desired,c.dt,.35,2.)
            self.pos[moving]=p[moving];self.vel[moving]=v[moving];self.vel[~moving]=0
            distance=np.linalg.norm(self.pos-old,axis=1);self.distance+=distance
            docked=self.alive & (self.phase==DOCKED)
            demand=np.where(moving,c.flight_power*c.dt+c.distance_energy*distance,c.idle_power*c.dt)
            demand[~self.alive|docked]=0
            spent=np.minimum(self.battery,demand);self.battery-=spent;self.consumed+=spent
            self.total-=c.energy_price*spent
            gain=np.minimum(c.capacity-self.battery,c.charge_rate*c.dt)*docked
            self.battery+=gain;self.received+=gain;self.charge_time+=docked*c.dt
            blocked=self.alive & (self.phase==STAGED) & (a==CHARGE)
            self.blocked_time+=blocked*c.dt
            depleted=self.alive & (self.battery<=1e-10)
            for i in np.flatnonzero(depleted):
                self.alive[i]=False;self.vel[i]=0;self._release(i);self.total[i]-=c.depletion_penalty
                self.events.append(dict(time=(self.tick+1)*c.dt,event='depleted',agent=int(i)))
            arrived=moving & self.alive & (np.linalg.norm(self.pos-targets,axis=1)<.25)
            for i in np.flatnonzero(arrived):
                self.vel[i]=0
                if self.phase[i]==OUTBOUND:
                    self.deliveries[i]+=1;self.total[i]+=self.values[i];self.phase[i]=RETURNING
                    self.events.append(dict(time=(self.tick+1)*c.dt,event='delivery',agent=int(i)))
                elif self.phase[i]==RETURNING:self.phase[i]=STAGED
                else:self.phase[i]=DOCKED
            self.tick+=1;self.time=self.tick*c.dt;self.snapshot()
        self.done=self.tick>=round(c.duration/c.dt) or not self.alive.any()
        return self.total-before,self.done

    def snapshot(self):
        if self.record:self.trace.append(dict(time=self.time,positions=self.pos.tolist(),velocity=self.vel.tolist(),
            phase=self.phase.tolist(),battery=self.battery.tolist(),alive=self.alive.tolist(),total=self.total.tolist(),
            deliveries=self.deliveries.tolist(),port_owner=self.port_owner.tolist()))

    def metrics(self):
        return dict(config=asdict(self.cfg),seed=self.seed,deliveries=self.deliveries.tolist(),values=self.values.tolist(),
            material=self.total.tolist(),team_return=float(self.total.sum()),alive=self.alive.tolist(),
            initial_battery=self.initial_battery.tolist(),battery=self.battery.tolist(),consumed=self.consumed.tolist(),
            received=self.received.tolist(),distance=self.distance.tolist(),charge_time=self.charge_time.tolist(),blocked_time=self.blocked_time.tolist())


def threshold_actions(world,threshold=.6):
    return np.where(world.battery<world.cfg.capacity*threshold,CHARGE,WORK)


def priority_actions(world):
    """Globally informed heuristic, not an information-matched optimum."""
    actions=threshold_actions(world,.4)
    candidates=[i for i in range(world.cfg.agents) if world.alive[i]
                and world.phase[i] in (STAGED,DOCKED) and actions[i]==CHARGE]
    ranked=sorted(candidates,key=lambda i:world.values[i]/(world.battery[i]+.5),reverse=True)
    for i in ranked[world.cfg.ports:]:actions[i]=WAIT
    return actions


def rollout_script(cfg,seed=0,threshold=.6,record=False):
    w=ChargingWorld(cfg,seed,record)
    while not w.done:w.step(priority_actions(w) if threshold=='priority' else threshold_actions(w,threshold))
    return w
