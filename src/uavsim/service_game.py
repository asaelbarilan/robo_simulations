"""Small sequential maintenance games using the existing native 3D kinematics.

This is an incentive-screening benchmark, not calibrated industrial hardware.
Flight lanes and ideal visible station indicators deliberately remove navigation
and perception learning. No agent-to-agent messages are exchanged. Training may
use others' material rewards when a social objective is explicitly selected.
"""
from dataclasses import dataclass, asdict
import numpy as np
from .core.kinematics import integrate_fleet


@dataclass
class ServiceConfig:
    agents: int = 6
    task: str = 'public'
    rounds: int = 8
    seconds_per_round: float = 12.
    dt: float = .5
    service_cost: float = .8
    job_value: float = 4.
    service_enabled: bool = True
    loss_round: int = -1
    loss_agent: int = 0

    def __post_init__(self):
        if self.task not in ('public', 'private', 'neighbor', 'unnecessary'):
            raise ValueError('Unknown task')
        if not 2 <= self.agents <= 16 or self.rounds < 1:
            raise ValueError('Invalid population/horizon')
        if self.dt <= 0 or self.seconds_per_round < 2 or self.service_cost < 0:
            raise ValueError('Invalid timing/cost')
        if not np.isclose(self.seconds_per_round/self.dt, round(self.seconds_per_round/self.dt)):
            raise ValueError('Round length must be a multiple of dt')


class ServiceWorld:
    """Actions: 0 inspect own station; 1 operate assigned maintenance switch.

    Successful service restores station availability for this round and the next.
    Public: all OTHER stations; private: own station; neighbor: next station in a
    ring. Unnecessary: stations are always available and maintenance has no effect.
    These dependency rules are experimental abstractions, not electrical models.
    """
    def __init__(self, cfg, seed=0, record=False):
        self.cfg, self.seed, self.record = cfg, seed, record
        n = cfg.agents
        rng = np.random.default_rng(seed)
        self.pos = np.column_stack((rng.uniform(9.5,10.5,n), 2+2*np.arange(n), np.full(n,3.)))
        self.vel = np.zeros((n,3))
        self.job = np.column_stack((np.full(n,16.), 2+2*np.arange(n), np.full(n,3.)))
        self.switch = self.job.copy(); self.switch[:,0] = 6.; self.switch[:,2] = 1.2
        self.power = np.full(n,2 if cfg.task == 'unnecessary' else 0,dtype=int)
        self.alive = np.ones(n,dtype=bool)
        self.total = np.zeros(n); self.distance = np.zeros(n)
        self.jobs = np.zeros(n,dtype=int); self.services = np.zeros(n,dtype=int)
        self.last_action = np.zeros(n,dtype=int)
        self.round = 0; self.time = 0.; self.trace = []; self.history = []
        self.snapshot()

    def observations(self):
        # Ideal station lamps are visible throughout this small open arena.
        # No position, intention, reward or hidden failure of another drone is
        # supplied to the deployed policy. IDs and station layout are pre-known.
        other = (self.power.sum()-self.power)/max(self.cfg.agents-1,1)
        bins = np.minimum(2, np.floor(other+1e-9).astype(int))
        return (((self.round*3+self.power)*3+bins)*2+self.last_action).astype(int)

    def snapshot(self):
        if self.record:
            self.trace.append(dict(time=round(self.time,3), round=self.round,
                positions=self.pos.tolist(), velocity=self.vel.tolist(), alive=self.alive.tolist(),
                power=self.power.tolist(), total=self.total.tolist(), jobs=self.jobs.tolist(),
                services=self.services.tolist(), actions=self.last_action.tolist()))

    def step(self, actions):
        c = self.cfg; n = c.agents
        if self.round >= c.rounds: raise RuntimeError('Episode complete')
        a = np.asarray(actions,dtype=int)
        if a.shape != (n,) or np.any((a<0)|(a>1)): raise ValueError('Invalid actions')
        if self.round == c.loss_round: self.alive[c.loss_agent] = False
        self.last_action = a.copy()
        target = np.where(a[:,None] == 1,self.switch,self.job)
        dwell = np.zeros(n)
        for tick in range(round(c.seconds_per_round/c.dt)):
            before = self.pos.copy()
            command = np.clip(1.4*(target-self.pos),-2.,2.)
            self.pos,self.vel = integrate_fleet(self.pos,self.vel,command,c.dt,.35,2.)
            self.pos[~self.alive] = before[~self.alive]; self.vel[~self.alive] = 0
            self.distance += np.linalg.norm(self.pos-before,axis=1)
            near = (np.linalg.norm(self.pos-target,axis=1)<.5)&self.alive
            dwell = np.where(near,dwell+c.dt,0.)
            self.time += c.dt
            if tick%2 == 0: self.snapshot()
        service = (a == 1)&(dwell >= 2)&self.alive
        if c.service_enabled:
            for i in np.flatnonzero(service):
                if c.task == 'public': self.power[np.arange(n) != i] = 2
                elif c.task == 'private': self.power[i] = 2
                elif c.task == 'neighbor': self.power[(i+1)%n] = 2
        if c.task == 'unnecessary': self.power[:] = 2
        produced = (a == 0)&(dwell >= 2)&(self.power>0)&self.alive
        material = c.job_value*produced-c.service_cost*service
        self.total += material; self.jobs += produced; self.services += service
        self.history.append(dict(round=self.round, actions=a.tolist(), service=service.tolist(),
            produced=produced.tolist(), material=material.tolist(), power=self.power.tolist()))
        self.power = np.maximum(0,self.power-1)
        self.round += 1; self.snapshot()
        return material, self.round == c.rounds

    def metrics(self):
        return dict(material=self.total.tolist(),team_return=float(self.total.sum()),
            jobs=int(self.jobs.sum()),services=int(self.services.sum()),distance=self.distance.tolist(),
            survivors=int(self.alive.sum()),config=asdict(self.cfg),seed=self.seed)


def social_reward(material, alpha):
    """alpha=0: own; alpha=1: total team reward (exact identity).

    Normalize by 1+alpha*(n-1) to control scale; a positive constant leaves
    preferences unchanged. Alpha is specified, NOT learned.
    """
    r = np.asarray(material,dtype=float)
    return (r+alpha*(r.sum()-r))/(1+alpha*(len(r)-1))


def rollout(cfg, q, seed, rng=None, epsilon=0., record=False, override_agent=None):
    rng = rng if rng is not None else np.random.default_rng(seed+700000)
    w = ServiceWorld(cfg,seed,record)
    transitions = []
    while w.round < cfg.rounds:
        obs = w.observations()
        values = q[np.arange(cfg.agents),obs]
        # Random ties prevent an implicit all-job prior in unvisited states.
        a = np.argmax(values+rng.uniform(0,1e-10,values.shape),axis=1)
        explore = rng.random(cfg.agents)<epsilon
        a[explore] = rng.integers(0,2,explore.sum())
        if override_agent is not None: a[override_agent] = 0
        r,done = w.step(a)
        transitions.append((obs,a,r,w.observations(),done))
    return w,transitions


def train(cfg,alpha,seed,episodes=600):
    """Independent tabular Q learning, distinct parameters per drone.

    gamma=1 for the finite horizon, 0.12 learning rate; no reward for helping
    itself. Epsilon anneals from .6 to .05 over 80% of training. Updates use
    complete recorded episodes in reverse order. No shared policy gradients.
    """
    rng = np.random.default_rng(seed)
    q = np.zeros((cfg.agents,(cfg.rounds+1)*18,2))
    curve = []
    for ep in range(episodes):
        epsilon = max(.05,.6-.55*ep/max(.8*episodes,1))
        w,transitions = rollout(cfg,q,seed*100000+ep,rng,epsilon)
        for obs,a,r,next_obs,done in reversed(transitions):
            idx = np.arange(cfg.agents)
            target = social_reward(r,alpha)
            if not done: target += q[idx,next_obs].max(axis=1)
            q[idx,obs,a] += .12*(target-q[idx,obs,a])
        curve.append(w.metrics()['team_return'])
    return q,curve
