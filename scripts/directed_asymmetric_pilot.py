import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_facility import rollout
from uavsim.directed_asymmetric import train

ROOT=Path('examples/directed_asymmetric_v1')


def run(spec):
    method,seed,actor,schedule=spec
    initialization="reset"
    mode="adapting"
    original=np.load(Path('examples/directed_stability_v1')/f'{method}_{seed}_120000.npy')
    initial=original.copy()
    if initialization=="reset":initial[actor]=0
    mask=np.ones(6,dtype=bool) if mode=='adapting' else np.arange(6)==actor
    restart_mask=(np.arange(6)==actor) if schedule=="new_high" else (np.arange(6)!=actor)
    q,curve=train(initial,mask,3900000+seed+100*actor,method,restart_mask)
    if mode=='frozen_exploring':np.testing.assert_array_equal(q[~mask],original[~mask])
    before=[rollout(original,s,False,method).metrics() for s in range(4000000,4000005)]
    after=[rollout(q,s,False,method).metrics() for s in range(4000000,4000005)]
    d=np.mean([np.array(a['material'])-b['material'] for a,b in zip(after,before)],axis=0)
    name=f'{method}_{seed}_actor{actor}_{schedule}'
    np.save(ROOT/f'{name}.npy',q)
    (ROOT/f'{name}.json').write_text(json.dumps(dict(schedule=schedule,initialization=initialization,selection=method,seed=seed,actor=actor,mode=mode,curve=curve,before=before,after=after)))
    return dict(name=name,schedule=schedule,initialization=initialization,selection=method,seed=seed,actor=actor,mode=mode,own_change=float(d[actor]),others_change=float(d.sum()-d[actor]),before_return=float(np.mean([x['team_return'] for x in before])),after_return=float(np.mean([x['team_return'] for x in after])),own_services=float(np.mean([x['cleans'][actor] for x in after])),own_removed=float(np.mean([x['removed'][actor] for x in after])))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=[1201,1202,1203],selection=['random','learned'],actors=list(range(6)),schedules=['new_high','partners_high'],steps=30000,source_checkpoint=120000,
        exploration='new_high: newcomer restarts .6->.05, others constant .05; partners_high reverses this; all actors update',reward='own material only',
        intervention='focal Q reset in all runs; complete factorial with stored both-high and both-low controls',
        evaluation_worlds=list(range(4000000,4000005)),seconds=1920,
        limitations='new world; same three source seeds; correlated actor/run replicates; matched RNG seeds may diverge after different trajectories',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_asymmetric.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    specs=[(m,s,a,k) for m in protocol['selection'] for s in protocol['seeds'] for a in protocol['actors'] for k in protocol['schedules']]
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,specs):
            rows.append(row);(ROOT/'summary.json').write_text(json.dumps(rows,indent=2))
            print(json.dumps(dict(done=len(rows),**row)),flush=True)


if __name__=='__main__':main()
