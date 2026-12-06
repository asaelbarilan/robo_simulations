import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_history import train,rollout

ROOT=Path('examples/directed_history_v1')


def run(spec):
    method,history,seed=spec
    q,curve,checkpoints=train(6,seed,method,history)
    name=f'{method}_history{int(history)}_seed{seed}';evaluations=[]
    for step,policy in checkpoints.items():
        np.save(ROOT/f'{name}_{step}.npy',policy)
        ev=[rollout(policy,s,method,history) for s in range(4400000,4400005)]
        evaluations.append(dict(steps=step,evaluation=ev))
    (ROOT/f'{name}.json').write_text(json.dumps(dict(selection=method,history=history,seed=seed,curve=curve,checkpoints=evaluations)))
    return dict(name=name,selection=method,history=history,seed=seed,checkpoints=[dict(steps=x['steps'],material=float(np.mean([r['metrics']['team_return'] for r in x['evaluation']])),services=sum(sum(r['metrics']['cleans']) for r in x['evaluation']),feasible_services=sum(sum(e['work_feasible'] for e in r['events']) for r in x['evaluation'])) for x in evaluations])


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=list(range(1301,1306)),selection=['random','learned'],history=[False,True],steps=120000,checkpoints=[30000,120000],agents=6,allow_self=False,
        reward='own material only, gamma .99',memory='previous own action kind (work/wait/service/unknown) and sign of observed own route-load-bin change since previous decision; 12 contexts',
        information='no partner identity, peer reward or messages; same ideal route gauges as baseline',
        exploration='fixed pilot decay to .05 at 24k; same schedule both histories and selectors',
        evaluation_worlds=list(range(4400000,4400005)),seconds=3840,
        limits='history multiplies Q table by12; possible sample-complexity/capacity confound; five fresh source seeds; no checkpoint selection by team return',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_history.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));done=[]
    specs=[(m,h,s) for m in protocol['selection'] for h in protocol['history'] for s in protocol['seeds']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,specs):
            done.append(row);(ROOT/'summary.json').write_text(json.dumps(done,indent=2));print(json.dumps(dict(done=len(done),**row)),flush=True)


if __name__=='__main__':main()
