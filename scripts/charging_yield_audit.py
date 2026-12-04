"""Matched unilateral charging-duration intervention; scripted, not learned."""
import argparse,json
from pathlib import Path
import numpy as np
from uavsim.charging_game import ChargingConfig,ChargingWorld,threshold_actions


def run(cfg,seed,agent,threshold):
    w=ChargingWorld(cfg,seed)
    while not w.done:
        actions=threshold_actions(w,.4)
        actions[agent]=threshold_actions(w,threshold)[agent]
        w.step(actions)
    return w.metrics()


p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=[]
for ports in (1,6):
    cfg=ChargingConfig(agents=6,ports=ports)
    for seed in range(1011000,1011020):
        for agent in range(6):
            long=run(cfg,seed,agent,.9);short=run(cfg,seed,agent,.25)
            delta=np.array(short['material'])-long['material'];own=float(delta[agent]);team=float(delta.sum())
            rows.append(dict(ports=ports,seed=seed,agent=agent,short=short,long=long,
                own_change=own,others_change=team-own,team_change=team,
                costly_help=bool(own< -1e-8 and team-own>1e-8),costly_team_gain=bool(own< -1e-8 and team>1e-8)))
    rs=[r for r in rows if r['ports']==ports]
    print(ports,'costly help',sum(r['costly_help'] for r in rs),'costly team gain',sum(r['costly_team_gain'] for r in rs),flush=True)
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps(dict(status='scripted intervention; not learned altruism',
    design='Only focal charging threshold changes .9 to .25; others stay .4 and react naturally; matched worlds',rows=rows),indent=2),encoding='utf8')
