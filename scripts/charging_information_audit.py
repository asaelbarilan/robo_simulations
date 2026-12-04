"""Frozen-policy removal of peer low-battery lamps, on fresh paired worlds."""
import argparse,json,hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
from uavsim.charging_game import ChargingConfig
from uavsim.charging_learning import rollout
from uavsim import charging_game,charging_learning,ball_learning,ball_optimization
from uavsim.core import kinematics


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    files=sorted(a.root.glob('charging_n*_seed*.json'))
    if len(files)!=36:raise ValueError('Wait for all36 matched models before information audit')
    rows=[]
    for path in files:
        m=json.loads(path.read_text());cfg=ChargingConfig(**m['config'])
        for module in (charging_game,charging_learning,ball_learning,ball_optimization,kinematics):
            source=Path(module.__file__)
            if hashlib.sha256(source.read_bytes()).hexdigest()!=m['protocol']['source_hashes'][source.name]:raise ValueError('Source drift')
        with np.load(path.with_suffix('.npz')) as ck:q=ck['logits']
        conditions={}
        for lamps in (True,False):
            conditions['visible' if lamps else 'hidden']=[rollout(replace(cfg,peer_lamps=lamps),q,s)[0].metrics()
                for s in range(1040000,1040020)]
        row=dict(model=m['key'],agents=cfg.agents,ports=cfg.ports,alpha=m['alpha'],seed=m['seed'],conditions=conditions)
        for name,rr in conditions.items():row[name+'_return']=float(np.mean([r['team_return'] for r in rr]))
        row['hidden_minus_visible']=row['hidden_return']-row['visible_return'];rows.append(row)
        print(m['key'],'lamp-removal change',round(row['hidden_minus_visible'],3),flush=True)
    out=dict(status='complete',design='Frozen policies; no retraining. Hide only peer low-battery lamps, retain positions and depot availability. Fresh paired20 worlds per checkpoint; stochastic execution.',
        limitation='Distribution shift diagnostic, not evidence that learning without these lamps is impossible.',rows=rows)
    (a.root/'information_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')


if __name__=='__main__':main()
