"""Exact finite-horizon joint-action reference for DEFAULT service-game timing.

All two-way station trips finish within a 12-second round, including dwell.
Therefore native trajectories reduce to a binary station-availability game at
decision boundaries. This solver is exponential and uses centralized full state.
It is a small-benchmark reference, not a scalable decentralized algorithm.
"""
import numpy as np
from .service_game import ServiceWorld


def solve(cfg):
    if cfg.agents>10 or cfg.seconds_per_round!=12 or cfg.dt!=.5 or cfg.loss_round!=-1:
        raise ValueError('Reference supports n<=10, default timing and no failures only')
    n=cfg.agents;m=1<<n;full=m-1
    masks=np.arange(m,dtype=np.int64)
    counts=np.array([int(v).bit_count() for v in masks])
    if cfg.task=='public':effect=np.where(counts==0,0,np.where(counts==1,full^masks,full))
    elif cfg.task=='private':effect=masks.copy()
    elif cfg.task=='neighbor':effect=((masks<<1)&full)|(masks>>(n-1))
    else:effect=np.full(m,full)
    if not cfg.service_enabled and cfg.task!='unnecessary':effect[:]=0
    produced=(masks[:,None]|effect[None,:])&(full^masks[None,:])
    rewards=cfg.job_value*counts[produced]-cfg.service_cost*counts[None,:]
    values=np.zeros(m);policies=[]
    for _ in range(cfg.rounds):
        score=rewards+values[effect][None,:]
        policy=score.argmax(axis=1);values=score[np.arange(m),policy]
        policies.append(policy)
    policies=np.array(policies[::-1])
    return policies,float(values[full if cfg.task=='unnecessary' else 0])


def execute(cfg,seed=910000):
    policy,optimal=solve(cfg);w=ServiceWorld(cfg,seed)
    while w.round<cfg.rounds:
        mask=sum((1<<i) for i,p in enumerate(w.power) if p>0)
        action=int(policy[w.round,mask])
        w.step([(action>>i)&1 for i in range(cfg.agents)])
    if not np.isclose(w.total.sum(),optimal):
        raise AssertionError('Macro reference did not reproduce in native dynamics')
    return dict(optimal_macro_return=optimal,native_rollout=w.metrics(),actions=w.history)
