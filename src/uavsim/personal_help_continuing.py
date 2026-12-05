"""Declared second experiment: hidden geometric encounter horizon.

Same material task rules as personal_help.py, but no known last opportunity.
Termination after each opportunity has probability.1; hard cap120 is hidden
and is a numerical truncation with probability .9**119, not infinite horizon.
"""
import numpy as np
from .personal_help import payoff
from .ball_optimization import AdamAscent


def rollout(cfg,q,seed,epsilon=0.,partner=None,force=None):
    rng=np.random.default_rng(seed);first=int(rng.integers(2))
    # Separate horizon stream avoids action random numbers changing termination.
    horizon=min(120,int(np.random.default_rng(seed+40000000).geometric(.1)))
    last=[2,2];total=np.zeros(2);tr=[]
    for t in range(horizon):
        i=(first+t)%2;s=last[1-i] if cfg.memory else 2
        z=q[i,s];p=np.exp(z-z.max());p/=p.sum();mix=(1-epsilon)*p+epsilon/2
        if i==1 and partner is not None:a={'never':0,'always':1,'reciprocal':int(last[0]!=0)}[partner]
        else:a=int(rng.choice(2,p=mix))
        if force is not None and t==force[0]:a=force[1]
        r=payoff(cfg,i,a);total+=r
        tr.append(dict(t=t,actor=i,state=s,action=a,prob=p,mixture=mix,reward=r));last[i]=a
    return total,tr


def train(cfg,seed,episodes,partner=None):
    q=np.zeros((2,3,2));base=np.zeros((2,3));opt=AdamAscent();curve=[]
    for ep in range(episodes):
        eps=max(.03,.2*(1-ep/(.8*episodes)))
        total,tr=rollout(cfg,q,seed*100000+ep,eps,partner)
        returns=np.zeros(2);g=np.zeros_like(q);updates=[]
        for x in reversed(tr):
            returns+=x['reward']/10;i=x['actor'];s=x['state'];a=x['action']
            if i==1 and partner is not None:continue
            score=-x['prob'].copy();score[a]+=1;score*=(1-eps)*x['prob'][a]/x['mixture'][a]
            g[i,s]+=(returns[i]-base[i,s])*score
            updates.append((i,s,returns[i]))
        q+=.03*opt.step(g)
        # Freeze baseline throughout an episode to avoid dependence on future
        # actions from revisiting the same state within this trajectory.
        for i,s,r in updates:base[i,s]+=.1*(r-base[i,s])
        if ep%20==0:curve.append(dict(episode=ep,personal=total.tolist(),opportunities=len(tr),help_rate=float(np.mean([x['action'] for x in tr]))))
    return q,curve


def evaluate(cfg,q,seeds,partner=None):
    rows=[]
    for seed in seeds:
        total,tr=rollout(cfg,q,seed,partner=partner)
        rows.append(dict(seed=seed,personal=total.tolist(),help_rate=float(np.mean([x['action'] for x in tr])),
            learner_help_rate=float(np.mean([x['action'] for x in tr if x['actor']==0])) if any(x['actor']==0 for x in tr) else None,
            opportunities=len(tr),first_actor=tr[0]['actor'],actions=[x['action'] for x in tr],actors=[x['actor'] for x in tr],rewards=[x['reward'].tolist() for x in tr]))
    return rows


def intervention(cfg,q,seeds,partner=None):
    rows=[]
    for seed in seeds:
        yes,tr=rollout(cfg,q,seed,partner=partner,force=(0,1));no,_=rollout(cfg,q,seed,partner=partner,force=(0,0));i=tr[0]['actor']
        rows.append(dict(seed=seed,actor=i,own_change=float(yes[i]-no[i]),others_change=float(yes[1-i]-no[1-i]),immediate_own_change=-cfg.help_cost-cfg.private_value))
    return rows
