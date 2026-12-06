import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_history_controls import train,rollout

ROOT=Path('examples/directed_history_controls_v1')


def run(spec):
    method,allow_self,seed=spec;steps=120000 if allow_self else 240000
    q,curve,checkpoints=train(6,seed,method,True,steps,allow_self)
    name=f'{method}_self{int(allow_self)}_seed{seed}';evaluations=[]
    if not allow_self:
        old=np.load(Path('examples/directed_history_v1')/f'{method}_history1_seed{seed}_120000.npy')
        np.testing.assert_array_equal(checkpoints[120000],old)
    for step,policy in checkpoints.items():
        np.save(ROOT/f'{name}_{step}.npy',policy)
        ev=[rollout(policy,s,method,True,allow_self=allow_self) for s in range(4700000,4700005)]
        evaluations.append(dict(steps=step,evaluation=ev))
    (ROOT/f'{name}.json').write_text(json.dumps(dict(selection=method,allow_self=allow_self,seed=seed,curve=curve,checkpoints=evaluations)))
    summary=[]
    for cp in evaluations:
        events=[e for r in cp['evaluation'] for e in r['events']]
        summary.append(dict(steps=cp['steps'],material=float(np.mean([r['metrics']['team_return'] for r in cp['evaluation']])),other_service=sum(not e['self_service'] for e in events),self_service=sum(e['self_service'] for e in events),strict_feasible_other=sum(not e['self_service'] and e['work_feasible'] and e['strict'] for e in events)))
    return dict(name=name,selection=method,allow_self=allow_self,seed=seed,checkpoints=summary)


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=list(range(1301,1306)),selection=['random','learned'],allow_self=[False,True],history=True,agents=6,
        training='without self-service: continuous world to240k, exact120k checkpoint equality; with self-service:120k from scratch, matched seeds',
        reward='own material only; same gamma .99 and epsilon decay to .05 at24k',
        evaluation_worlds=list(range(4700000,4700005)),seconds=3840,
        comparisons='duration effect only no-self120k vs240k; capability effect only no-self120k vs self120k',
        limitations='capability changes action set/target geometry and dependency; not pure motive manipulation; random selector does not choose beneficiary; no team-return model selection',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_history_controls.py','src/uavsim/directed_history.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));done=[]
    specs=[(m,a,s) for a in protocol['allow_self'] for m in protocol['selection'] for s in protocol['seeds']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(run,specs):
            done.append(r);(ROOT/'summary.json').write_text(json.dumps(done,indent=2));print(json.dumps(dict(done=len(done),**r)),flush=True)


if __name__=='__main__':main()
