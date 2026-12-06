import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_action_probe import probe

ROOT=Path('examples/directed_action_probe_v1')


def run(row):
    nh,ph=row['new_high'],row['partners_high']
    if nh and ph:folder='directed_adaptation_v1'
    elif not nh and not ph:folder='directed_low_exploration_v1'
    else:folder='directed_asymmetric_v1'
    path=Path('examples')/folder/f"{row['name']}.npy";q=np.load(path)
    cases=[probe(q,s,row['selection'],row['actor']) for s in range(4100000,4100003)]
    name=f"{row['selection']}_{row['seed']}_actor{row['actor']}_new{int(nh)}_partners{int(ph)}"
    result=dict(name=name,selection=row['selection'],seed=row['seed'],actor=row['actor'],new_high=nh,partners_high=ph,source=str(path),source_hash=hashlib.sha256(path.read_bytes()).hexdigest(),cases=cases)
    (ROOT/f'{name}.json').write_text(json.dumps(result))
    return dict(name=name,selection=row['selection'],seed=row['seed'],actor=row['actor'],new_high=nh,partners_high=ph,found=sum(c['found'] for c in cases))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=json.loads(Path('examples/directed_asymmetric_v1/factorial.json').read_text());assert len(rows)==144
    protocol=dict(source='all 144 reset-newcomer factorial checkpoints, no performance selection',worlds=list(range(4100000,4100003)),search_steps=1920,horizons=[1,100,500,1920,3840],gamma=.99,
        event='first policy-selected focal service, not conditioned on usefulness or eventual return',
        intervention='one initial action service versus work versus wait; all subsequent policies frozen',
        randomness='common per-relative-time and per-actor random seeds across arms after initial joint decision',
        limits='conditional on observed first service; finite horizon; not best response or cumulative suppression; three source seeds with correlated checkpoints/roles/worlds',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_action_probe.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));done=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,rows):
            done.append(row);(ROOT/'summary.json').write_text(json.dumps(done,indent=2))
            print(json.dumps(dict(done=len(done),**row)),flush=True)


if __name__=='__main__':main()
