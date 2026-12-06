import json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_history_probe import probe

ROOT=Path('examples/directed_history_probe_240k_v1')


def run(spec):
    method,seed,world=spec;path=Path('examples/directed_history_controls_v1')/f'{method}_self0_seed{seed}_240000.npy';q=np.load(path)
    result=probe(q,world,method)
    name=f'{method}_{seed}_world{world}'
    (ROOT/f'{name}.json').write_text(json.dumps(dict(selection=method,seed=seed,source=str(path),source_hash=hashlib.sha256(path.read_bytes()).hexdigest(),**result)))
    return dict(name=name,selection=method,seed=seed,world=world,events=len(result['cases']))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=list(range(1301,1306)),selection=['random','learned'],checkpoint=240000,worlds=list(range(4500000,4500005)),search_steps=3840,branch_replicates=3,horizons=[1,100,500,1920,3840],gamma=.99,
        criterion='first per actor service chosen while own work feasible and service Q decision margin >1e-8; no outcome selection',
        state='clone physical world AND pre-decision memory; forced action updates memory to actual action',
        policy='all frozen; common per-time/per-actor RNG keys across alternatives, independent branch replicate keys',
        limits='conditional first-event sample; five source seeds; correlated actors/worlds; three stochastic replicates not confidence intervals',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_history_probe.py','src/uavsim/directed_history.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));done=[]
    specs=[(m,s,w) for m in protocol['selection'] for s in protocol['seeds'] for w in protocol['worlds']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(run,specs):
            done.append(r);(ROOT/'summary.json').write_text(json.dumps(done,indent=2));print(json.dumps(dict(done=len(done),**r)),flush=True)


if __name__=='__main__':main()
