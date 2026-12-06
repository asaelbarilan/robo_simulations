"""Predeclared own-reward comparison; no best-model selection."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config, train as primitive, rollout
from uavsim.private_options import train as options

OUT = Path('examples/strict_private_v1')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(seeds=[1001,1002,1003], agents=[3,6], methods=['primitive','options'],
                    steps=30000, gamma=.99, coupling='shared', clean_rate=.75,
                    eval_seeds=list(range(2100000,2100010)), seconds=960,
                    objective='own material reward only; all fixed-budget models reported',
                    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                            ['src/uavsim/persistent_facility.py','src/uavsim/private_options.py']})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[]
    for n in protocol['agents']:
        for method in protocol['methods']:
            for seed in protocol['seeds']:
                name=f'n{n}_{method}_seed{seed}'
                cfg=Config(agents=n)
                if method=='primitive': q,curve=primitive(cfg,0,.99,seed,protocol['steps'])
                else: q,curve=options(cfg,seed,protocol['steps'])
                np.save(OUT/f'{name}.npy',q)
                ev=[rollout(cfg,q,s,protocol['seconds']).metrics() for s in protocol['eval_seeds']]
                row=dict(name=name,n=n,method=method,seed=seed,config=asdict(cfg),curve=curve,evaluation=ev)
                (OUT/f'{name}.json').write_text(json.dumps(row))
                summary=dict(name=name,mean_return=float(np.mean([x['team_return'] for x in ev])),
                             mean_cleans=float(np.mean([sum(x['cleans']) for x in ev])))
                rows.append(summary)
                (OUT/'summary.json').write_text(json.dumps(rows,indent=2))
                print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
