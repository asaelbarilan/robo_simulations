"""Synchronous shared-world SAR. Policies receive local observations, never this world.

Units: metres, seconds, radians. Beacon sensing is ideal range/LOS sensing, not
learned visual perception. Rendering and evaluation may access ground truth.
"""
from dataclasses import dataclass, asdict
import copy
import math
import numpy as np
from .core.kinematics import integrate
from .adapters.gym.deterministic_env import Obstacle


@dataclass
class Config:
    agents: int = 6
    tasks: int = 6
    seed: int = 1061
    duration: float = 100.
    dt: float = .2
    size: float = 30.
    sensor_range: float = 8.
    radio_range: float = 18.
    radio_delay: float = .4
    packet_loss: float = .05
    communication: bool = True
    coalition: int = 2
    dwell: float = 2.
    heterogeneous: bool = False
    loss_agent: int = 0
    loss_time: float = 18.
    hazard_rate: float = 0.
    scene: str = 'open'

    def __post_init__(self):
        if not 1 <= self.agents <= 16 or not 1 <= self.tasks <= 30:
            raise ValueError('agents must be 1..16 and tasks 1..30')
        if self.dt <= 0 or self.duration <= 0 or self.size < 20 or self.dwell <= 0:
            raise ValueError('Invalid world/time configuration')
        if not 0 <= self.packet_loss <= 1 or self.radio_delay < 0 or self.hazard_rate < 0:
            raise ValueError('Invalid network/hazard configuration')
        if self.coalition < 1 or self.coalition > 6:
            raise ValueError('coalition must be 1..6')
        if self.scene not in ('open', 'clutter'):
            raise ValueError('Unknown SAR scene')


def segment_box(a, b, box, margin=0.):
    """Exact segment versus expanded axis-aligned box (conservative sphere sweep)."""
    lo, hi = 0., 1.
    for k in range(3):
        d = b[k] - a[k]
        lower, upper = box.center[k]-box.half[k]-margin, box.center[k]+box.half[k]+margin
        if abs(d) < 1e-12:
            if not lower <= a[k] <= upper: return False
        else:
            p, q = sorted(((lower-a[k])/d, (upper-a[k])/d))
            lo, hi = max(lo, p), min(hi, q)
            if lo > hi: return False
    return True


def swept_distance(a, b, c, d):
    r, v = a-c, (b-a)-(d-c)
    t = np.clip(-np.dot(r, v)/max(np.dot(v, v), 1e-12), 0, 1)
    return float(np.linalg.norm(r+t*v))


class World:
    radius = .23

    def __init__(self, config=None):
        self.cfg = config or Config()
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        self.time, self.tick = 0., 0
        self.pos = np.array([[2., 2.+i*(c.size-4)/max(c.agents-1, 1), 3.] for i in range(c.agents)])
        self.vel = np.zeros_like(self.pos)
        self.yaw = np.zeros(c.agents)
        self.alive = np.ones(c.agents, dtype=bool)
        self.skills = ['medic' if i % 3 == 0 else 'carrier' for i in range(c.agents)]
        self.speed = np.array([1.6 if c.heterogeneous and s == 'medic' else 2.2 for s in self.skills])
        self.obstacles = [] if c.scene == 'open' else [
            Obstacle(np.array([14., 9., 2.]), np.array([1.2, 2., 2.]), 'rubble'),
            Obstacle(np.array([20., 22., 2.]), np.array([1.2, 2., 2.]), 'rubble')]
        self.tasks = []
        for k in range(c.tasks):
            for _ in range(10000):
                p = np.array([rng.uniform(7, c.size-3), rng.uniform(3, c.size-3), 3.])
                if all(np.linalg.norm(p-np.array(t['position'])) > 4 for t in self.tasks) and all(o.distance(p) > 3 for o in self.obstacles): break
            else: raise ValueError('Too many tasks for this world size')
            self.tasks.append(dict(id=k, position=p.tolist(), required=c.coalition,
                                   medic=c.heterogeneous and k % 2 == 0, done=False, progress=0.))
        self.known = [{} for _ in self.pos]
        self.peers = [{} for _ in self.pos]
        self.intent = [None for _ in self.pos]
        self.pending, self.events, self.trace = [], [], []
        self.sent, self.delivered = 0, 0
        self.distance = np.zeros(c.agents)
        self.credit = np.zeros(c.agents)
        # Exogenous random fields are indexed by tick and agent/link; changing
        # policy decisions does not consume a different random sequence.
        count = math.ceil(c.duration/c.dt)+2
        self.hazard_draw = np.random.default_rng(c.seed+100000).random((count, c.agents))
        self.radio_draw = np.random.default_rng(c.seed+200000).random((count, c.agents, c.agents))

    def los(self, a, b):
        return not any(segment_box(a, b, o) for o in self.obstacles)

    def observations(self):
        due, self.pending = [p for p in self.pending if p[0] <= self.time+1e-8], [p for p in self.pending if p[0] > self.time+1e-8]
        for _, receiver, sender, payload in due:
            if not self.alive[receiver]: continue
            self.delivered += 1
            self.peers[receiver][sender] = payload['peer']
            for tid, info in payload['known'].items():
                if tid not in self.known[receiver] or info['seen'] > self.known[receiver][tid]['seen']:
                    self.known[receiver][tid] = copy.deepcopy(info)
        result = {}
        for i in range(len(self.pos)):
            if not self.alive[i]: continue
            for task in self.tasks:
                p = np.array(task['position'])
                if np.linalg.norm(p-self.pos[i]) <= self.cfg.sensor_range and self.los(self.pos[i], p):
                    self.known[i][task['id']] = dict(task, seen=self.time)
            visible = [dict(id=j, position=self.pos[j].tolist(), velocity=self.vel[j].tolist())
                       for j in range(len(self.pos)) if j != i and self.alive[j] and np.linalg.norm(self.pos[j]-self.pos[i]) < self.cfg.sensor_range and self.los(self.pos[i], self.pos[j])]
            result[i] = dict(id=i, time=self.time, position=self.pos[i].copy(), velocity=self.vel[i].copy(),
                             skill=self.skills[i], speed=self.speed[i], size=self.cfg.size, agents=self.cfg.agents,
                             tasks=copy.deepcopy(self.known[i]), peers=copy.deepcopy(self.peers[i]), neighbors=visible,
                             obstacles=[dict(center=o.center.tolist(), half=o.half.tolist()) for o in self.obstacles if o.distance(self.pos[i]) < self.cfg.sensor_range])
        return result

    def disable(self, i, reason):
        if self.alive[i]:
            self.alive[i] = False
            self.vel[i] = 0
            self.intent[i] = None
            self.events.append(dict(time=round(self.time, 4), kind='loss', agent=int(i), reason=reason))

    def step(self, actions):
        c = self.cfg
        if self.time >= c.duration-1e-8: raise RuntimeError('Episode complete')
        for i in range(c.agents):
            if i == c.loss_agent and self.time >= c.loss_time-1e-8: self.disable(i, 'scheduled failure')
            hazard = c.hazard_rate * math.exp(-((self.pos[i, 0]-20)**2+(self.pos[i, 1]-15)**2)/55)
            if self.hazard_draw[self.tick, i] < 1-math.exp(-hazard*c.dt): self.disable(i, 'environmental hazard')
        before = self.pos.copy()
        for i in range(c.agents):
            if not self.alive[i]: continue
            action = actions.get(i, dict(velocity=[0, 0, 0], intent=None))
            v = np.asarray(action['velocity'], dtype=float)
            if v.shape != (3,) or not np.isfinite(v).all(): raise ValueError('Velocity must be a finite 3-vector')
            self.intent[i] = action.get('intent')
            self.pos[i], self.vel[i], _ = integrate(self.pos[i], self.vel[i], self.yaw[i], v, 0, c.dt, .35, self.speed[i])
            if np.linalg.norm(self.vel[i, :2]) > .05: self.yaw[i] = math.atan2(self.vel[i, 1], self.vel[i, 0])
        for i in range(c.agents):
            if not self.alive[i]: continue
            if np.any(self.pos[i, :2] < self.radius) or np.any(self.pos[i, :2] > c.size-self.radius) or self.pos[i, 2] < self.radius:
                self.disable(i, 'boundary collision')
            elif any(segment_box(before[i], self.pos[i], o, self.radius) for o in self.obstacles): self.disable(i, 'obstacle collision')
        collisions = set()
        ids = np.flatnonzero(self.alive)
        for ix, i in enumerate(ids):
            for j in ids[ix+1:]:
                if swept_distance(before[i], self.pos[i], before[j], self.pos[j]) < 2*self.radius:
                    collisions.update((i, j))
        for i in sorted(collisions): self.disable(i, 'drone collision')
        self.distance += np.linalg.norm(self.pos-before, axis=1)
        for task in self.tasks:
            if task['done']: continue
            ids = [i for i in np.flatnonzero(self.alive) if np.linalg.norm(self.pos[i]-task['position']) <= 1.8 and np.linalg.norm(self.vel[i]) < .7]
            ready = len(ids) >= task['required'] and (not task['medic'] or any(self.skills[i] == 'medic' for i in ids))
            task['progress'] = task['progress']+c.dt if ready else 0.
            if task['progress'] >= c.dwell-1e-8:
                task['done'] = True
                self.credit[ids] += 1/len(ids)
                self.events.append(dict(time=round(self.time+c.dt, 4), kind='rescue', task=task['id'], agents=[int(i) for i in ids]))
        # Freeze payloads before delivery: a packet cannot traverse multiple hops
        # within a tick, even for configured zero delay.
        if c.communication and self.tick % max(1, round(1/c.dt)) == 0:
            for i in np.flatnonzero(self.alive):
                payload = dict(peer=dict(position=self.pos[i].tolist(), intent=self.intent[i], skill=self.skills[i], seen=self.time), known=copy.deepcopy(self.known[i]))
                for j in np.flatnonzero(self.alive):
                    if i == j or np.linalg.norm(self.pos[i]-self.pos[j]) > c.radio_range: continue
                    self.sent += 1
                    if self.radio_draw[self.tick, i, j] >= c.packet_loss:
                        self.pending.append((self.time+max(c.dt, c.radio_delay), int(j), int(i), copy.deepcopy(payload)))
        self.time += c.dt
        self.tick += 1

    def snapshot(self):
        return dict(time=round(self.time, 3), positions=self.pos.round(4).tolist(), velocities=self.vel.round(4).tolist(),
                    yaw=self.yaw.round(4).tolist(), alive=self.alive.tolist(), intent=self.intent.copy(),
                    tasks=copy.deepcopy(self.tasks), delivered=self.delivered)

    def metrics(self):
        return dict(rescued=sum(t['done'] for t in self.tasks), total=self.cfg.tasks,
                    survivors=int(self.alive.sum()), distance=float(self.distance.sum()), messages=self.sent,
                    delivered=self.delivered, collisions=sum(e['kind']=='loss' and 'collision' in e['reason'] for e in self.events))

    def mission_metrics(self):
        """Separate mission-end losses from continued post-completion motion.

        Completion time is null for unfinished missions; it is never silently
        replaced by the horizon as if completion had occurred. A capped time
        is reported separately for all-scenario comparisons.
        """
        completed=all(task['done'] for task in self.tasks)
        rescue_times=[e['time'] for e in self.events if e['kind']=='rescue']
        completion=max(rescue_times) if completed and rescue_times else None
        endpoint=completion if completion is not None else self.time
        losses=[e for e in self.events if e['kind']=='loss']
        mission_losses=[e for e in losses if e['time']<=endpoint+1e-8]
        by_cause={reason:sum(e['reason']==reason for e in mission_losses)
                  for reason in sorted({e['reason'] for e in mission_losses})}
        return dict(completed=completed,completion_time=completion,
                    evaluation_endpoint=endpoint,capped_completion_time=completion if completion is not None else self.cfg.duration,
                    survivors_at_endpoint=self.cfg.agents-len(mission_losses),
                    losses_before_endpoint=len(mission_losses),
                    losses_after_completion=len(losses)-len(mission_losses),
                    losses_by_cause=by_cause,
                    rescued_fraction=sum(t['done'] for t in self.tasks)/self.cfg.tasks)


def rollout(config, policy_factory, record=False):
    world = World(config)
    policies = [policy_factory(i) for i in range(config.agents)]
    if record: world.trace.append(world.snapshot())
    while world.time < config.duration-1e-8:
        obs = world.observations()
        actions = {i: policies[i].act(o) for i, o in obs.items()}
        world.step(actions)
        if record and world.tick % max(1, round(.4/config.dt)) == 0: world.trace.append(world.snapshot())
    return world
