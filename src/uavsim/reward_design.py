"""Offline finite-difference reward design under an explicit team objective."""
import numpy as np
from .ball_optimization import train
from .ball_learning import rollout


def learn_weight(evaluate,steps=4,initial=.5,delta=.25,rate=.2):
    if not 0<=initial<=1 or delta<=0 or rate<=0 or steps<1:raise ValueError('Invalid design parameters')
    alpha=float(initial);history=[]
    for iteration in range(steps):
        lo=max(0.,alpha-delta);hi=min(1.,alpha+delta)
        low,low_details=evaluate(lo,iteration)
        high,high_details=evaluate(hi,iteration)
        if not np.isfinite([low,high]).all():raise ValueError('Nonfinite validation fitness')
        gradient=(high-low)/(hi-lo)
        new=float(np.clip(alpha+rate*gradient,0.,1.))
        history.append(dict(iteration=iteration,before=alpha,low_alpha=lo,high_alpha=hi,
            low_fitness=float(low),high_fitness=float(high),gradient=float(gradient),after=new,
            low_details=low_details,high_details=high_details))
        alpha=new
    return alpha,history


def design(cfg,seed):
    def evaluate(alpha,iteration):
        inner_seed=100*seed+iteration
        logits,_,curve=train(cfg,alpha,inner_seed,episodes=200,optimizer='adam')
        worlds=list(range(1020000+100*iteration,1020020+100*iteration))
        records=[rollout(cfg,logits,s,greedy=False)[0].metrics() for s in worlds]
        fitness=float(np.mean([r['team_return'] for r in records]))/10
        return fitness,dict(inner_seed=inner_seed,episodes=200,validation=records,curve=curve)
    return learn_weight(evaluate)
