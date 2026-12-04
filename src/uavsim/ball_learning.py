"""Independent tabular policy-gradient learner for the aerial relay options."""
import numpy as np
from .ball_relay import BallWorld,HOLD

STATES=168


def encode(obs):
    distance=min(6,int(np.linalg.norm(obs['goal']-obs['position'])/3))
    budget=2 if obs['remaining']>6.5 else 1 if obs['remaining']>.02 else 0
    receiver=any(p['position'][0]>obs['position'][0]+.5 for p in obs['teammates'])
    time=min(3,int(obs['time']/6))
    return ((distance*3+budget)*2+int(receiver))*4+time


def local_mask(obs,passing_enabled=True):
    if not obs['carrying']:return np.array([False,False,False,True])
    receiver=any(p['position'][0]>obs['position'][0]+.5 for p in obs['teammates'])
    return np.array([obs['remaining']>.02,receiver and passing_enabled,True,True])


def distribution(logits,mask,epsilon):
    values=np.where(mask,logits,-np.inf)
    prob=np.exp(values-values.max());prob/=prob.sum()
    mixed=(1-epsilon)*prob+epsilon*mask/mask.sum()
    return prob,mixed


def rollout(cfg,logits,seed,rng=None,epsilon=0.,greedy=True,record=False):
    rng=rng if rng is not None else np.random.default_rng(seed+700000)
    w=BallWorld(cfg,seed,record);trajectory=[]
    while not w.done:
        actor=w.owner;state=None;prob=mixed=None;action=HOLD
        if actor is not None:
            obs=w.observations()[actor];state=encode(obs);mask=local_mask(obs,cfg.passing_enabled)
            prob,mixed=distribution(logits[actor,state],mask,epsilon)
            if greedy:action=int(np.argmax(np.where(mask,logits[actor,state],-np.inf)+rng.uniform(0,1e-10,4)))
            else:action=int(rng.choice(4,p=mixed))
        reward,_=w.step(action)
        trajectory.append(dict(actor=actor,state=state,action=action,prob=prob,mixed=mixed,reward=reward))
    return w,trajectory


def train(cfg,alpha,seed,episodes=600,learning_rate=.03):
    logits=np.zeros((3,STATES,4));baseline=np.zeros((3,STATES))
    rng=np.random.default_rng(seed);curve=[]
    for ep in range(episodes):
        epsilon=max(.03,.15-.12*ep/max(.8*episodes,1))
        w,trajectory=rollout(cfg,logits,10000*seed+ep,rng,epsilon,greedy=False)
        gradient=np.zeros_like(logits);returns=np.zeros(3);baseline_updates=[]
        for step in reversed(trajectory):
            r=step['reward'];returns+=(r+alpha*(r.sum()-r))/10
            i=step['actor']
            if i is None:continue
            s=step['state'];a=step['action'];p=step['prob'];mixture=step['mixed']
            advantage=returns[i]-baseline[i,s]
            grad=-p.copy();grad[a]+=1
            # Correct score gradient of (1-epsilon)*softmax + epsilon*uniform.
            grad*=(1-epsilon)*p[a]/mixture[a]
            gradient[i,s]+=advantage*grad
            baseline_updates.append((i,s,float(returns[i])))
        logits+=learning_rate*gradient
        for i,s,value in baseline_updates:baseline[i,s]+=.1*(value-baseline[i,s])
        curve.append(dict(goal=w.reason=='goal',team_return=float(w.total.sum()),passes=w.completed_passes))
    return logits,baseline,curve
