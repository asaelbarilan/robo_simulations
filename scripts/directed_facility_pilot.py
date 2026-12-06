import json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_facility import train,rollout

ROOT=Path('examples/directed_facility_v1')


def run(spec):
    allow,selection,seed=spec;q,curve=train(6,seed,allow,selection)
    ev=[rollout(q,s,allow,selection).metrics() for s in range(3500000,3500005)]
    name=f'self{int(allow)}_{selection}_seed{seed}';np.save(ROOT/f'{name}.npy',q)
    (ROOT/f'{name}.json').write_text(json.dumps(dict(allow_self=allow,selection=selection,seed=seed,curve=curve,evaluation=ev)))
    return dict(name=name,allow_self=allow,selection=selection,seed=seed,
                material=float(np.mean([r['team_return'] for r in ev])),
                services=float(np.mean([sum(r['cleans']) for r in ev])),
                transferred_to_others=float(np.mean([np.sum(r['transfers'])-np.trace(r['transfers']) for r in ev])))


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(agents=6,seeds=[1201,1202,1203],allow_self=[False,True],selection=['random','learned'],steps=30000,
                  observation='own route dirt, candidate route dirt/distance bins and self indicator; no partner identity or peer reward/history',
                  parameter_sharing='within each actor, same service value function for every candidate with same features',
                  reward='own deliveries and own service costs only',
                  eligibility='self exclusion is an abstract capability constraint, not a validated hardware constraint',
                  evaluation_seeds=list(range(3500000,3500005)),seconds=1920,
                  limits='ideal public route gauges; crossing trajectories, no collision/contact physics; random selector averages recipient values',
                  exploration='uniform WORK/WAIT/SERVICE then uniform eligible recipient for both methods',
                  source_hash=hashlib.sha256(Path('src/uavsim/directed_facility.py').read_bytes()).hexdigest())
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[]
    specs=[(a,m,s) for a in protocol['allow_self'] for m in protocol['selection'] for s in protocol['seeds']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(run,specs):
            rows.append(r);(ROOT/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)


if __name__=='__main__':main()
