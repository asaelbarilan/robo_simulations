"""Independent learned charging options; fixed reward preferences."""
import numpy as np
from .charging_game import ChargingWorld,STAGED,DOCKED,WAIT
from .ball_optimization import AdamAscent
from .ball_learning import distribution

STATES=288


def encode(obs):
    battery=min(5,int(6*obs['battery']/obs['capacity']))
    docked=int(obs['phase']==DOCKED);value=int(obs['job_value']>4)
    busy=int(obs['free_ports']==0)
    need=int(any(p['low_battery'] is True for p in obs['peers']))
    time=min(2,int(3*obs['time']/obs['duration']))
    return (((((battery*2+docked)*2+value)*2+busy)*2+need)*3+time)


def rollout(cfg,logits,seed,rng=None,epsilon=0.,greedy=False,record=False):
    rng=rng if rng is not None else np.random.default_rng(seed+600000)
    w=ChargingWorld(cfg,seed,record);trajectory=[]
    while not w.done:
        acts=np.full(cfg.agents,WAIT);records=[]
        for i,obs in enumerate(w.observations()):
            if not obs['alive'] or obs['phase'] not in (STAGED,DOCKED):continue
            state=encode(obs);p,m=distribution(logits[i,state],np.ones(3,dtype=bool),epsilon)
            action=int(np.argmax(logits[i,state]+rng.uniform(0,1e-10,3))) if greedy else int(rng.choice(3,p=m))
            acts[i]=action;records.append((i,state,action,p,m))
        reward,_=w.step(acts);trajectory.append((reward,records))
    return w,trajectory


def train(cfg,alpha,seed,episodes=600):
    logits=np.zeros((cfg.agents,STATES,3));baseline=np.zeros((cfg.agents,STATES))
    opt=AdamAscent();rng=np.random.default_rng(seed);curve=[]
    for ep in range(episodes):
        epsilon=max(.03,.2-.17*ep/max(.8*episodes,1))
        w,trajectory=rollout(cfg,logits,seed*10000+ep,rng,epsilon)
        gradient=np.zeros_like(logits);returns=np.zeros(cfg.agents);updates=[]
        for reward,records in reversed(trajectory):
            returns+=(reward+alpha*(reward.sum()-reward))/30
            for i,s,a,p,m in records:
                g=-p.copy();g[a]+=1;g*=(1-epsilon)*p[a]/m[a]
                gradient[i,s]+=(returns[i]-baseline[i,s])*g
                updates.append((i,s,returns[i]))
        logits+=.03*opt.step(gradient)
        for i,s,v in updates:baseline[i,s]+=.1*(v-baseline[i,s])
        curve.append(dict(team_return=float(w.total.sum()),deliveries=int(w.deliveries.sum()),survivors=int(w.alive.sum())))
    return logits,baseline,curve
