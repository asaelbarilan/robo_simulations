import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.persistent_facility import Config,CLEAN,WORK
from uavsim.partner_response_audit import branch

ROOT=Path('examples/partner_response_v1')


def run(spec):
    source,world,actor=spec
    original=np.load(f'examples/private_local_history_v1/history1_seed{source}_step120000.npy')
    arms={};effects={}
    for learning in (False,True):
        for action in (WORK,CLEAN):
            q,result=branch(Config(agents=6),original,world,actor,action,learning)
            result['final_q_hash']=hashlib.sha256(q.tobytes()).hexdigest()
            arms[f'{int(learning)}_{action}']=result
        effects[int(learning)]={}
        for horizon in (1,100,1000,10000):
            yes=arms[f'{int(learning)}_{CLEAN}']['records'][horizon]
            no=arms[f'{int(learning)}_{WORK}']['records'][horizon]
            d=np.array(yes['material'])-no['material'];dd=np.array(yes['discounted_material'])-no['discounted_material']
            dc=np.array(yes['cleans'])-no['cleans']
            effects[int(learning)][horizon]=dict(own=float(d[actor]),others=float(d.sum()-d[actor]),
                                                discounted_own=float(dd[actor]),discounted_others=float(dd.sum()-dd[actor]),
                                                others_clean=float(dc.sum()-dc[actor]))
    row=dict(source=source,world=world,actor=actor,arms=arms,effects=effects)
    name=f'seed{source}_world{world}_actor{actor}'
    (ROOT/f'{name}.json').write_text(json.dumps(row,indent=2))
    return dict(name=name,source=source,world=world,actor=actor,effects=effects)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(sources=list(range(1101,1106)),worlds=[3400000,3400001],actors=list(range(6)),
                  horizons=[1,100,1000,10000],arms='CLEAN versus WORK at t0, crossed with partner updates on/off',
                  epsilon=.05,focal='always frozen Q; exploratory actions allowed',reward='own material reward only',
                  selection='all roles and source teams; no successful-case selection',
                  limitations='initial ready states only; fresh world and empty histories; not a trained causal predictor or best-response solver',
                  hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                          ['src/uavsim/partner_response_audit.py','src/uavsim/private_local_history.py','src/uavsim/persistent_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    specs=[(s,w,a) for s in protocol['sources'] for w in protocol['worlds'] for a in protocol['actors']]
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,specs):
            rows.append(row);(ROOT/'summary.json').write_text(json.dumps(rows,indent=2))
            print('completed',len(rows),'of',len(specs),row['name'],flush=True)


if __name__=='__main__':main()
