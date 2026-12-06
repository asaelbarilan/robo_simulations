"""Personal-return adaptation against frozen or adapting learned partners. Only personal material rewards.

Uses existing facility actions and physics; no social objective or peer reward.
Option termination is the next IDLE state, with per-second discounting.
This is a partially observed multi-agent heuristic, not a convergence claim.
"""
import numpy as np
from .persistent_facility import World, STATES, IDLE, WAIT


def target(rewards, gamma, next_value):
    return sum(gamma**k * r for k, r in enumerate(rewards)) + gamma**len(rewards)*next_value


def train(cfg, seed, initial_q, learning_mask, steps=30000, gamma=.99, show_activity=True, exploration_mask=None):
    w = World(cfg, seed)
    n = cfg.agents
    q = np.array(initial_q, dtype=float, copy=True)
    learning_mask = np.asarray(learning_mask, dtype=bool)
    if q.shape != (n, STATES, 3) or learning_mask.shape != (n,):
        raise ValueError("policy or learning-mask shape")
    exploration_mask = learning_mask if exploration_mask is None else np.asarray(exploration_mask,dtype=bool)
    if exploration_mask.shape != (n,): raise ValueError("exploration-mask shape")
    rng = np.random.default_rng(seed + 900000)
    start_state = np.zeros(n, dtype=int)
    start_action = np.zeros(n, dtype=int)
    accumulated = np.zeros(n)
    discount = np.ones(n)
    updates = np.zeros(n, dtype=int)
    curve = []
    for t in range(steps):
        ready = w.phase == IDLE
        s = w.observations(show_activity)
        a = np.argmax(q[np.arange(n), s] + rng.uniform(0, 1e-9, (n, 3)), axis=1)
        eps = max(.05, .6 - .55*t/(.8*steps))
        explore = (rng.random(n) < eps) & exploration_mask
        a[explore] = rng.integers(0, 3, explore.sum())
        a[~ready] = WAIT
        start_state[ready] = s[ready]
        start_action[ready] = a[ready]
        accumulated[ready] = 0
        discount[ready] = 1
        personal_reward = w.step(a)
        accumulated += discount * personal_reward
        discount *= gamma
        ns = w.observations(show_activity)
        ended = np.flatnonzero((w.phase == IDLE) & learning_mask)
        for i in ended:
            key = (i, start_state[i], start_action[i])
            q[key] += .08 * (accumulated[i] + discount[i]*q[i, ns[i]].max() - q[key])
            updates[i] += 1
        if (t+1) % 500 == 0:
            curve.append(dict(**w.metrics(), updates=updates.tolist()))
    # A budget cutoff is not a terminal state. Unfinished options are not
    # falsely assigned zero continuation; at most one per agent is censored.
    return q, curve
