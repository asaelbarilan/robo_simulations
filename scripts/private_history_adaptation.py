import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.persistent_facility import Config
from uavsim.private_local_history import rollout
from uavsim.private_history_adaptation import train

ROOT=Path('examples/private_history_adaptation_v1')


def run(spec):
    history,seed,actor,mode=spec;cfg=Config(agents=6)
    original=np.load(Path('examples/private_local_history_v1')/f'history{int(history)}_seed{seed}_step120000.npy')
    q=original.copy();q[actor]=0
    mask=np.ones(6,dtype=bool) if mode=='adapting' else np.arange(6)==actor
    q,curve=train(cfg,seed+2900000+actor*100,q,mask,history)
    if mode=='frozen_exploring':np.testing.assert_array_equal(q[~mask],original[~mask])
    before=[rollout(cfg,original,s,history).metrics() for s in range(3000000,3000005)]
    after=[rollout(cfg,q,s,history).metrics() for s in range(3000000,3000005)]
    delta=np.mean([np.array(a['material'])-b['material'] for a,b in zip(after,before)],axis=0)
    name=f'history{int(history)}_seed{seed}_actor{actor}_{mode}'
    np.save(ROOT/f'{name}.npy',q)
    (ROOT/f'{name}.json').write_text(json.dumps(dict(history=history,seed=seed,actor=actor,mode=mode,before=before,after=after,curve=curve)))
    return dict(name=name,history=history,seed=seed,actor=actor,mode=mode,
                own_change=float(delta[actor]),others_change=float(delta.sum()-delta[actor]),
                before_return=float(np.mean([r['team_return'] for r in before])),
                after_return=float(np.mean([r['team_return'] for r in after])))


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds=list(range(1101,1106)),actors=list(range(6)),history=[False,True],
                  modes=['frozen_exploring','adapting'],steps=30000,
                  exploration='identical epsilon schedule for all six actors in both modes',
                  source_checkpoint=120000,focal_initialization='zero Q',
                  reward='own material only',evaluation_worlds=list(range(3000000,3000005)),seconds=1920,
                  selection='all roles, all seeds; includes collapsed source without history',
                  limitations='new adaptation world and empty histories; no mid-world replacement; same-history opponents only',
                  hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                          ['src/uavsim/private_history_adaptation.py','src/uavsim/private_local_history.py','src/uavsim/persistent_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    specs=[(h,s,a,m) for h in protocol['history'] for s in protocol['seeds'] for a in protocol['actors'] for m in protocol['modes']]
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,specs):
            rows.append(row);(ROOT/'summary.json').write_text(json.dumps(rows,indent=2))
            print(json.dumps(dict(done=len(rows),**row)),flush=True)


if __name__=='__main__':main()
