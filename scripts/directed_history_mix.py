import json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_history_controls import rollout

ROOT=Path('examples/directed_history_mix_v1')
SOURCE=Path('examples/directed_history_controls_v1')


def run(spec):
    method,steps,offset=spec
    paths=[SOURCE/f'{method}_self0_seed{s}_{steps}.npy' for s in range(1301,1306)]
    sources=[np.load(p) for p in paths]
    q=np.stack([sources[(i+offset)%5][i] for i in range(6)])
    name=f'{method}_{steps}_offset{offset}';np.save(ROOT/f'{name}.npy',q)
    ev=[rollout(q,s,method,True) for s in range(4700000,4700005)]
    baseline=[]
    for seed in range(1301,1306):
        data=json.loads((SOURCE/f'{method}_self0_seed{seed}.json').read_text())
        baseline.append(dict(seed=seed,evaluation=next(c['evaluation'] for c in data['checkpoints'] if c['steps']==steps)))
    (ROOT/f'{name}.json').write_text(json.dumps(dict(selection=method,steps=steps,offset=offset,role_sources=[1301+(i+offset)%5 for i in range(6)],source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},evaluation=ev)))
    events=[e for r in ev for e in r['events']]
    return dict(name=name,selection=method,steps=steps,offset=offset,material=float(np.mean([r['metrics']['team_return'] for r in ev])),source_mean=float(np.mean([r['metrics']['team_return'] for b in baseline for r in b['evaluation']])),strict_feasible_other=sum(e['strict'] and e['work_feasible'] and not e['self_service'] for e in events),services=len(events))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(source_seeds=list(range(1301,1306)),selection=['random','learned'],steps=[120000,240000],offsets=list(range(5)),
        mixing='actor i retains role i and receives Q from source index (i+offset)%5; all offsets retained',
        evaluation_worlds=list(range(4700000,4700005)),seconds=3840,
        comparison='all source teams already evaluated on identical worlds; compare mean over all offsets with mean over sources',
        memory='each robot starts unknown own memory, as in source evaluations; no policy updates during evaluation',
        limitations='correlated mixtures; five source seeds; tests compatibility, not continued adaptation or learned reciprocity',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_history_controls.py','src/uavsim/directed_history.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[]
    specs=[(m,s,o) for m in protocol['selection'] for s in protocol['steps'] for o in protocol['offsets']]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(run,specs):
            rows.append(r);(ROOT/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(dict(done=len(rows),**r)),flush=True)


if __name__=='__main__':main()
