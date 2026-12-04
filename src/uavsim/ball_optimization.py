"""Optimizer-only comparison; V1 learner and environment remain unchanged."""
import numpy as np
from .ball_learning import STATES, rollout

class AdamAscent:
    """Bias-corrected Adam direction; one dense update per episode."""
    def __init__(self, beta1=.9, beta2=.999, epsilon=1e-8):
        self.beta1=beta1;self.beta2=beta2;self.epsilon=epsilon
        self.m=None;self.v=None;self.t=0

    def step(self, gradient):
        if self.m is None:
            self.m=np.zeros_like(gradient);self.v=np.zeros_like(gradient)
        self.t+=1
        self.m=self.beta1*self.m+(1-self.beta1)*gradient
        self.v=self.beta2*self.v+(1-self.beta2)*gradient**2
        return (self.m/(1-self.beta1**self.t))/(np.sqrt(self.v/(1-self.beta2**self.t))+self.epsilon)


def train(cfg,alpha,seed,episodes=600,learning_rate=.03,optimizer="sgd"):
    if optimizer not in ("sgd", "adam"): raise ValueError(optimizer)
    updater=AdamAscent()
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
        logits+=learning_rate*(gradient if optimizer=="sgd" else updater.step(gradient))
        for i,s,value in baseline_updates:baseline[i,s]+=.1*(value-baseline[i,s])
        curve.append(dict(goal=w.reason=='goal',team_return=float(w.total.sum()),passes=w.completed_passes))
    return logits,baseline,curve
