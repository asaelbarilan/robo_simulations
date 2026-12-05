"""Personal-return-only screening games with native 3D option trajectories.

These are alternating donation opportunities, NOT full navigation/SLAM tasks.
The two task realizations share a game structure; they are not independent
evidence of generalization. Travel options are deterministic and cached after
native integration. Each opportunity resets to a new encounter (no teleport
is represented as continuous flight). No social reward or shared parameters.
"""
from dataclasses import dataclass,asdict
from functools import lru_cache
import numpy as np
from .core.kinematics import integrate_fleet
from .ball_optimization import AdamAscent


@dataclass(frozen=True)
class Config:
    task: str='passage'
    condition: str='repeated'
    memory: bool=True
    private_value: float=1.
    help_cost: float=.2
    beneficiary_value: float=4.
    rounds: int=12

    def __post_init__(self):
        if self.task not in ('passage','mapping'):raise ValueError(self.task)
        if self.condition not in ('repeated','single','independent'):raise ValueError(self.condition)
        if self.rounds<1 or min(self.private_value,self.help_cost,self.beneficiary_value)<0:raise ValueError('Invalid parameters')

    @property
    def horizon(self):return 1 if self.condition=='single' else self.rounds


@lru_cache(maxsize=None)
def route(task,condition,actor,action):
    """Fixed options, dt=.25, 10-second encounter. Targets fully reachable.

    Passage: an upstream priority holder uses its own slot or enters a bay;
    the other vehicle's opportunity expires if blocked. This priority rule
    is infrastructure, not learned right-of-way or collision avoidance.
    Mapping: reference-capable donor scans its own patch or occupies a
    pre-surveyed reference station. Recipient's localization-quality gain is
    an abstract task rule, not visual odometry or absolute pose from hovering.
    """
    pos=np.array([[6.,10.,2.],[14.,10.,2.]])
    vel=np.zeros((2,3));target=pos.copy();other=1-actor
    if task=='passage':
        target[actor]=[10.,7. if action else 10.,2.]
        if action or condition=='independent':target[other]=[10.,13.,2.]
    else:
        target[actor]=[6.+8*actor,7. if action else 13.,3.]
        target[other]=[6.+8*other,13.,3.]
    frames=[]
    for t in range(41):
        frames.append(dict(time=t*.25,positions=pos.tolist(),velocity=vel.tolist()))
        if t<40:pos,vel=integrate_fleet(pos,vel,1.5*(target-pos),.25,.35,2.)
    assert np.max(np.linalg.norm(pos-target,axis=1))<.2
    return frames


def payoff(cfg,actor,action):
    route(cfg.task,cfg.condition,actor,action)
    r=np.zeros(2);r[actor]=-cfg.help_cost if action else cfg.private_value
    r[1-actor]=cfg.beneficiary_value if action or cfg.condition=='independent' else (1. if cfg.task=='mapping' else 0.)
    return r


def state(cfg,t,last_partner):
    # Own clock and ideal observed partner action (0=work,1=help,2=not yet seen).
    return t*3+(last_partner if cfg.memory else 2)


def rollout(cfg,logits,seed,epsilon=0.,greedy=False,partner=None,force=None):
    rng=np.random.default_rng(seed);first=int(rng.integers(2));last=[2,2]
    total=np.zeros(2);trajectory=[]
    for t in range(cfg.horizon):
        i=(first+t)%2;s=state(cfg,t,last[1-i]);z=logits[i,s];p=np.exp(z-z.max());p/=p.sum()
        mix=(1-epsilon)*p+epsilon/2
        if i==1 and partner is not None:
            a={'never':0,'always':1,'reciprocal':int(last[0]!=0)}[partner]
        else:a=int(np.argmax(z+rng.uniform(0,1e-10,2))) if greedy else int(rng.choice(2,p=mix))
        if force is not None and t==force[0]:a=force[1]
        r=payoff(cfg,i,a);total+=r
        trajectory.append(dict(t=t,actor=i,state=s,action=a,prob=p,mixture=mix,reward=r))
        last[i]=a
    return total,trajectory


def train(cfg,seed,episodes=2400,partner=None):
    q=np.zeros((2,cfg.horizon*3,2));baseline=np.zeros(q.shape[:2]);opt=AdamAscent();curve=[]
    for ep in range(episodes):
        eps=max(.03,.2*(1-ep/(.8*episodes)))
        total,tr=rollout(cfg,q,seed*100000+ep,eps,partner=partner)
        g=np.zeros_like(q);returns=np.zeros(2)
        for x in reversed(tr):
            # ONLY the agent's own future material rewards. No team objective.
            returns+=x['reward']/10
            i=x['actor'];s=x['state'];a=x['action']
            if i==1 and partner is not None:continue
            score=-x['prob'].copy();score[a]+=1
            score*=(1-eps)*x['prob'][a]/x['mixture'][a]
            g[i,s]+=(returns[i]-baseline[i,s])*score
            baseline[i,s]+=.1*(returns[i]-baseline[i,s])
        q+=.03*opt.step(g)
        if ep%20==0:curve.append(dict(episode=ep,personal=total.tolist(),help_rate=float(np.mean([x['action'] for x in tr]))))
    return q,curve


def evaluate(cfg,q,seeds,partner=None):
    rows=[]
    for seed in seeds:
        total,tr=rollout(cfg,q,seed,partner=partner)
        rows.append(dict(seed=seed,personal=total.tolist(),help_rate=float(np.mean([x['action'] for x in tr])),
            learner_help_rate=float(np.mean([x['action'] for x in tr if x['actor']==0])) if any(x['actor']==0 for x in tr) else None,
            first_actor=tr[0]['actor'],actions=[x['action'] for x in tr],actors=[x['actor'] for x in tr],rewards=[x['reward'].tolist() for x in tr]))
    return rows


def intervention(cfg,q,seeds,partner=None):
    """Force first actor to help versus work; all subsequent policies respond.

    Coupled random streams; frozen policies. The immediate cost is constant,
    but lifetime cost may be recovered. Not a full best-response equilibrium.
    """
    rows=[]
    for seed in seeds:
        yes,hy=rollout(cfg,q,seed,partner=partner,force=(0,1))
        no,hn=rollout(cfg,q,seed,partner=partner,force=(0,0));i=hy[0]['actor']
        rows.append(dict(seed=seed,actor=i,own_change=float(yes[i]-no[i]),others_change=float(yes[1-i]-no[1-i]),
            immediate_own_change=float(hy[0]['reward'][i]-hn[0]['reward'][i])))
    return rows
