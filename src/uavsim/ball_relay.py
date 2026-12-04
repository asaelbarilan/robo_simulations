"""Native 3D cooperative ball relay, with explicit fixed handling primitives.

Not full soccer: off-ball drones hover, aiming and reception are scripted. The
learnable decision is whether to advance, pass, shoot or wait while carrying.
"""
from dataclasses import dataclass,asdict
import math
import numpy as np
from .core.kinematics import integrate_fleet

ADVANCE,PASS,SHOOT,HOLD=range(4)


@dataclass
class BallConfig:
    movement_budget: float = 6.
    duration: float = 24.
    dt: float = .1
    decision_seconds: float = 1.
    sensor_range: float = 8.
    launch_speed: float = 10.
    gravity: float = 9.81
    catch_radius: float = .65
    goal_radius: float = 1.
    goal_credit: float = 10.
    motion_cost: float = .03
    launch_cost: float = .1
    passing_enabled: bool = True

    def __post_init__(self):
        if min(self.movement_budget,self.duration,self.dt,self.decision_seconds,self.sensor_range,
               self.launch_speed,self.gravity,self.catch_radius,self.goal_radius)<=0:
            raise ValueError('Positive physical parameters required')
        if not np.isclose(self.decision_seconds/self.dt,round(self.decision_seconds/self.dt)):
            raise ValueError('Decision duration must be divisible by dt')


def ballistic_launch(origin,target,gravity,max_speed):
    delta=np.asarray(target)-origin
    horizontal=float(np.linalg.norm(delta[:2]))
    flight_time=max(.2,math.sqrt(2*horizontal/gravity))
    velocity=delta/flight_time;velocity[2]+=.5*gravity*flight_time
    speed=np.linalg.norm(velocity)
    return velocity*min(1.,max_speed/max(speed,1e-12))


def segment_hit(a,b,point,radius):
    """Earliest segment/sphere contact fraction, or None."""
    delta=b-a;relative=a-point;aa=float(delta@delta)
    cc=float(relative@relative-radius*radius)
    if cc<=0:return 0.
    if aa<1e-15:return None
    bb=2*float(relative@delta);disc=bb*bb-4*aa*cc
    if disc<0:return None
    t=(-bb-math.sqrt(disc))/(2*aa)
    return float(t) if 0<=t<=1 else None


class BallWorld:
    def __init__(self,cfg=None,seed=0,record=False):
        self.cfg=cfg or BallConfig();self.seed=seed;self.record=record
        rng=np.random.default_rng(seed)
        anchors=np.array([[3.,6.,3.],[9.,4.,3.],[15.,8.,4.]])
        anchors[:,1]+=rng.uniform(-.2,.2,3)
        anchors[:,2]+=rng.uniform(-.08,.08,3)
        order=rng.permutation(3);self.pos=anchors[order].copy();self.initial_positions=self.pos.copy()
        self.owner=int(np.flatnonzero(order==0)[0]);self.initial_owner=self.owner
        self.vel=np.zeros((3,3));self.remaining=np.full(3,self.cfg.movement_budget)
        self.goal=np.array([21.,6.,3.]);self.ball=self.pos[self.owner].copy();self.ball_velocity=np.zeros(3)
        self.last_thrower=None;self.ball_age=0.;self.time=0.;self.done=False;self.scorer=None;self.reason=None
        self.total=np.zeros(3);self.distance=np.zeros(3);self.launches=np.zeros(3,dtype=int)
        self.pass_attempts=np.zeros(3,dtype=int);self.completed_passes=0;self.trace=[];self.events=[]
        self.snapshot()

    def visible_receivers(self,i):
        return [j for j in range(3) if j!=i and self.pos[j,0]>self.pos[i,0]+.5
                and np.linalg.norm(self.pos[j]-self.pos[i])<=self.cfg.sensor_range]

    def observations(self):
        return [dict(id=i,time=self.time,position=self.pos[i].copy(),remaining=float(self.remaining[i]),
            carrying=self.owner==i,goal=self.goal.copy(),
            teammates=[dict(id=j,position=self.pos[j].copy()) for j in range(3) if j!=i
                       and np.linalg.norm(self.pos[j]-self.pos[i])<=self.cfg.sensor_range]) for i in range(3)]

    def action_mask(self,i):
        mask=np.array([self.remaining[i]>.02,bool(self.visible_receivers(i)) and self.cfg.passing_enabled,True,True])
        return mask if self.owner==i else np.array([False,False,False,True])

    def snapshot(self):
        if self.record:self.trace.append(dict(time=round(self.time,4),positions=self.pos.tolist(),
            velocities=self.vel.tolist(),ball=self.ball.tolist(),owner=self.owner,
            remaining=self.remaining.tolist(),total=self.total.tolist(),done=self.done,reason=self.reason))

    def score(self,scorer):
        self.done=True;self.reason='goal';self.scorer=int(scorer)
        self.total[scorer]+=self.cfg.goal_credit
        self.events.append(dict(time=self.time,event='goal',agent=int(scorer)))

    def step(self,action):
        if self.done:raise RuntimeError('Episode complete')
        if action not in range(4):raise ValueError('Unknown ball action')
        before_return=self.total.copy();c=self.cfg;actor=self.owner
        command=np.zeros((3,3))
        if actor is not None:
            if not self.action_mask(actor)[action]:raise ValueError('Unavailable action')
            if action==ADVANCE:
                target=self.goal+np.array([1.,0,0]);delta=target-self.pos[actor]
                command[actor]=delta/max(np.linalg.norm(delta),1e-9)*2.
            elif action in (PASS,SHOOT):
                if action==PASS:
                    receiver=min(self.visible_receivers(actor),key=lambda j:np.linalg.norm(self.pos[j]-self.pos[actor]))
                    target=self.pos[receiver].copy();self.pass_attempts[actor]+=1
                else:target=self.goal.copy()
                self.ball=self.pos[actor].copy();self.ball_velocity=ballistic_launch(self.ball,target,c.gravity,c.launch_speed)
                self.last_thrower=actor;self.ball_age=0.;self.owner=None
                self.launches[actor]+=1;self.total[actor]-=c.launch_cost
                self.events.append(dict(time=self.time,event='pass' if action==PASS else 'shot',agent=actor))
        for _ in range(round(c.decision_seconds/c.dt)):
            old=self.pos.copy()
            proposed,velocity=integrate_fleet(self.pos,self.vel,command,c.dt,.35,2.)
            displacement=proposed-old;length=np.linalg.norm(displacement,axis=1)
            scale=np.minimum(1.,self.remaining/np.maximum(length,1e-12))
            self.pos=old+displacement*scale[:,None]
            self.vel=velocity;self.vel[scale<1-1e-10]=0
            moved=np.linalg.norm(self.pos-old,axis=1)
            self.remaining=np.maximum(0,self.remaining-moved);self.distance+=moved;self.total-=c.motion_cost*moved
            if self.owner is not None:
                self.ball=self.pos[self.owner].copy()
                if self.ball[0]>=self.goal[0] and np.linalg.norm(self.ball[1:]-self.goal[1:])<=c.goal_radius:
                    self.score(self.owner)
            else:
                start=self.ball.copy();acc=np.array([0.,0.,-c.gravity])
                end=start+self.ball_velocity*c.dt+.5*acc*c.dt*c.dt
                self.ball_velocity+=acc*c.dt;self.ball_age+=c.dt
                events=[]
                if end[0]>start[0] and start[0]<=self.goal[0]<=end[0]:
                    t=(self.goal[0]-start[0])/(end[0]-start[0]);point=start+t*(end-start)
                    if np.linalg.norm(point[1:]-self.goal[1:])<=c.goal_radius:events.append((t,'goal',self.last_thrower))
                for j in range(3):
                    if j==self.last_thrower:continue
                    # Relative swept path also accounts for receiver drift.
                    t=segment_hit(start-old[j],end-self.pos[j],np.zeros(3),c.catch_radius)
                    if t is not None:events.append((t,'catch',j))
                if end[2]<=.15 and end[2]<start[2]:events.append((max(0.,(start[2]-.15)/(start[2]-end[2])),'floor',None))
                if events:
                    t,kind,j=min(events,key=lambda e:e[0]);self.ball=start+t*(end-start)
                    if kind=='goal':self.score(j)
                    elif kind=='catch':
                        self.owner=j;self.ball=self.pos[j].copy();self.ball_velocity[:]=0;self.completed_passes+=1
                        self.events.append(dict(time=self.time,event='catch',agent=j))
                    else:self.done=True;self.reason='ball_on_floor'
                else:self.ball=end
            self.time+=c.dt
            if self.time>=c.duration-1e-8 and not self.done:self.done=True;self.reason='timeout'
            self.snapshot()
            if self.done:break
        return self.total-before_return,self.done

    def metrics(self):
        return dict(config=asdict(self.cfg),seed=self.seed,goal=self.reason=='goal',reason=self.reason,
            scorer=self.scorer,initial_owner=self.initial_owner,time=self.time,material=self.total.tolist(),
            team_return=float(self.total.sum()),distance=self.distance.tolist(),launches=self.launches.tolist(),
            pass_attempts=self.pass_attempts.tolist(),completed_passes=self.completed_passes)


def scripted(world,kind='relay'):
    if world.owner is None:return HOLD
    i=world.owner;mask=world.action_mask(i)
    if kind=='relay':
        if mask[PASS]:return PASS
        return SHOOT
    if kind=='solo':
        if np.linalg.norm(world.goal-world.pos[i])<8.:return SHOOT
        return ADVANCE if mask[ADVANCE] else SHOOT
    if kind=='hold':return HOLD
    raise ValueError('Unknown scripted policy')


def run_script(cfg,seed,kind,record=False):
    w=BallWorld(cfg,seed,record)
    while not w.done:w.step(scripted(w,kind))
    return w
