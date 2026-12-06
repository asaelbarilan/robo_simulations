import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_facility import rollout
from uavsim.directed_schedule import train

ROOT=Path('examples/directed_low_exploration_v1')


def run(spec):
    method,seed,actor,initialization=spec
    mode="adapting"
    original=np.load(Path('examples/directed_stability_v1')/f'{method}_{seed}_120000.npy')
    initial=original.copy()
    if initialization=="reset":initial[actor]=0
    mask=np.ones(6,dtype=bool) if mode=='adapting' else np.arange(6)==actor
    q,curve=train(initial,mask,3900000+seed+100*actor,method,epsilon=.05)
    if mode=='frozen_exploring':np.testing.assert_array_equal(q[~mask],original[~mask])
    before=[rollout(original,s,False,method).metrics() for s in range(4000000,4000005)]
    after=[rollout(q,s,False,method).metrics() for s in range(4000000,4000005)]
    d=np.mean([np.array(a['material'])-b['material'] for a,b in zip(after,before)],axis=0)
    name=f'{method}_{seed}_actor{actor}_{initialization}'
    np.save(ROOT/f'{name}.npy',q)
    (ROOT/f'{name}.json').write_text(json.dumps(dict(initialization=initialization,selection=method,seed=seed,actor=actor,mode=mode,curve=curve,before=before,after=after)))
    return dict(name=name,initialization=initialization,selection=method,seed=seed,actor=actor,mode=mode,own_change=float(d[actor]),others_change=float(d.sum()-d[actor]),before_return=float(np.mean([x['team_return'] for x in before])),after_return=float(np.mean([x['team_return'] for x in after])),own_services=float(np.mean([x['cleans'][actor] for x in after])),own_removed=float(np.mean([x['removed'][actor] for x in after])))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=[1201,1202,1203],selection=['random','learned'],actors=list(range(6)),initializations=['retained','reset'],steps=30000,source_checkpoint=120000,
        exploration='constant .05 for all actors; all actors update',reward='own material only',
        intervention='retained versus reset focal Q crossed with low exploration; matched restart-exploration data already stored',
        evaluation_worlds=list(range(4000000,4000005)),seconds=1920,
        limitations='new world; same three source seeds; correlated actor/run replicates; matched RNG seeds may diverge after different trajectories',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_schedule.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    specs=[(m,s,a,k) for m in protocol['selection'] for s in protocol['seeds'] for a in protocol['actors'] for k in protocol['initializations']]
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,specs):
            rows.append(row);(ROOT/'summary.json').write_text(json.dumps(rows,indent=2))
            print(json.dumps(dict(done=len(rows),**row)),flush=True)


if __name__=='__main__':main()
