"""Observation-only private Q learning for the existing directed facility.

Experimental adapter, not a paper reproduction or evidence of learned helping.
Each learner receives only its percept and its own material reward. Bounded
last-seen memory is engineered input, not learned memory or a social objective.
Station identity/map are known; peer activity is deliberately not encoded yet.
"""
import math
import numpy as np

from .facility_observation import ObservationMemory, observe
from .directed_facility import DirectedWorld, WAIT
from .persistent_facility import IDLE


class LocalLearner:
    def __init__(self, identity, agents, seed, max_age=0, gamma=.99, rate=.08):
        if not 0 <= identity < agents or max_age < 0:
            raise ValueError('identity or memory age')
        if not 0 <= gamma < 1 or not 0 < rate <= 1:
            raise ValueError('learning parameters')
        self.identity, self.agents, self.max_age = identity, agents, max_age
        self.gamma, self.rate = gamma, rate
        self.memory = ObservationMemory(agents)
        self.rng = np.random.default_rng(seed)
        self.q = {}
        self.pending = None
        self.accumulated, self.discount = 0., 1.
        self.updates = 0

    def candidates(self, percept):
        """No world access. Unknown load has its own symbol, never zero."""
        if percept.observer != self.identity or len(percept.station_positions) != self.agents:
            raise ValueError('percept owner/population')
        own = int(np.clip(np.floor(percept.own_load), 0, 6))
        pairs = [(0, (own, -1, -1, -1, -1, 0)),
                 (1, (own, -1, -1, -1, -1, 1))]
        for j, position in enumerate(percept.station_positions):
            if j == self.identity:
                continue
            value = self.memory.recall('gauges', j, percept.time, self.max_age)
            # Age 0=current, 1=remembered; max_age provides a fixed expiry.
            need, age = (-1, -1) if value is None else (min(2, int(value[1] // 2)), int(value[0] > 0))
            distance = min(3, int(np.linalg.norm(np.asarray(position)-percept.own_position) // 5))
            pairs.append((j+2, (own, j, need, age, distance, 2)))
        return pairs

    def decision(self, percept, epsilon=0., learning=True):
        if not 0 <= epsilon <= 1:
            raise ValueError('epsilon')
        self.memory.update(percept)
        if percept.own_phase != IDLE:
            return WAIT
        pairs = self.candidates(percept)
        values = np.array([self.q.get(key, 0.) for _, key in pairs])
        if self.pending is not None and learning:
            old = self.q.get(self.pending, 0.)
            self.q[self.pending] = old + self.rate * (self.accumulated + self.discount * values.max() - old)
            self.updates += 1
            values = np.array([self.q.get(key, 0.) for _, key in pairs])
        if self.rng.random() < epsilon:
            # Match work/wait/service exploration probabilities of the old task.
            kind = int(self.rng.integers(3))
            index = kind if kind < 2 else int(self.rng.integers(2, len(pairs)))
        else:
            index = int(np.argmax(values + self.rng.uniform(0, 1e-9, len(values))))
        action, self.pending = pairs[index]
        self.accumulated, self.discount = 0., 1.
        return action

    def reward(self, own_reward):
        if not np.isscalar(own_reward) or not math.isfinite(float(own_reward)):
            raise ValueError('one finite personal reward required')
        if self.pending is None:
            raise ValueError('reward before first decision')
        self.accumulated += self.discount * float(own_reward)
        self.discount *= self.gamma


def train(agents=6, seed=0, steps=1000, radius=5., max_age=0):
    """Continuous task; no reset on delivery and no group-reward selection.

Training truncation leaves the last unfinished option unupdated. This wrapper
does not supply social rewards, peer payoffs, world state or scripted partners.
"""
    if steps <= 0:
        raise ValueError('steps')
    world = DirectedWorld(agents, seed, False)
    learners = [LocalLearner(i, agents, seed+900000+i, max_age) for i in range(agents)]
    for t in range(steps):
        epsilon = max(.05, .6-.55*t/(.8*steps))
        actions = [agent.decision(observe(world, i, radius), epsilon) for i, agent in enumerate(learners)]
        rewards = world.step(actions)
        for i, agent in enumerate(learners):
            agent.reward(float(rewards[i]))
    return learners, world
