"""Frozen-policy causal interventions and mixing of independently learned teams."""
import json
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config, rollout

ROOT=Path('examples/strict_private_v1')


def main():
    results=[]
    for n in (3,6):
        for method in ('primitive','options'):
            policies=[np.load(ROOT/f'n{n}_{method}_seed{s}.npy') for s in (1001,1002,1003)]
            for j,q in enumerate(policies):
                # Same identity, different independently trained team; no scripted partners.
                mixed=np.stack([policies[(j+i)%3][i] for i in range(n)])
                cases=[]
                for seed in range(2200000,2200005):
                    cfg=Config(agents=n)
                    base=rollout(cfg,q,seed,960)
                    mix=rollout(cfg,mixed,seed,960)
                    changes=[]
                    for i in range(n):
                        disabled=rollout(cfg,q,seed,960,override=(i,'skip_clean'))
                        delta=base.total-disabled.total
                        changes.append(dict(agent=i,own=float(delta[i]),others=float(delta.sum()-delta[i])))
                    cases.append(dict(seed=seed,baseline=base.metrics(),mixed=mix.metrics(),clean_contributions=changes))
                row=dict(n=n,method=method,training_seed=1001+j,cases=cases)
                results.append(row)
                (ROOT/'diagnostics.json').write_text(json.dumps(results,indent=2))
                print(n,method,1001+j,'base',np.mean([x['baseline']['team_return'] for x in cases]),
                      'mixed',np.mean([x['mixed']['team_return'] for x in cases]),flush=True)


if __name__=='__main__':main()
