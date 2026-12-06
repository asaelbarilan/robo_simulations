"""Continuous training with the pilot exploration schedule, then learned-team mixing."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from uavsim.directed_facility import DirectedWorld, choose, future, rollout, WAIT
from uavsim.persistent_facility import IDLE

ROOT = Path('examples/directed_stability_v1')
SEEDS = [1201, 1202, 1203]
CHECKPOINTS = [30000, 60000, 120000]


def run(spec):
    selection, seed = spec
    n = 6
    w = DirectedWorld(n, seed, False)
    q = np.zeros((n, 7, 3, 4, 2, 3))
    rng = np.random.default_rng(seed + 900000)
    keys = [None] * n
    acc = np.zeros(n)
    discount = np.ones(n)
    curve, evaluations = [], []
    name = f'{selection}_{seed}'
    for t in range(CHECKPOINTS[-1]):
        a = np.full(n, WAIT)
        for i in np.flatnonzero(w.phase == IDLE):
            a[i], keys[i] = choose(q, w, i, rng, selection, max(.05, .6-.55*t/24000))
            acc[i] = 0
            discount[i] = 1
        r = w.step(a)
        acc += discount*r
        discount *= .99
        for i in np.flatnonzero(w.phase == IDLE):
            key = (i, *keys[i])
            q[key] += .08*(acc[i]+discount[i]*future(q, w, i, selection)-q[key])
        if (t+1) % 500 == 0:
            curve.append(w.metrics())
        if t+1 in CHECKPOINTS:
            if t+1 == 30000:
                original = np.load(Path('examples/directed_facility_v1')/f'self0_{selection}_seed{seed}.npy')
                np.testing.assert_array_equal(q, original)
            np.save(ROOT/f'{name}_{t+1}.npy', q)
            ev = [rollout(q, s, False, selection).metrics() for s in range(3700000, 3700005)]
            evaluations.append(dict(steps=t+1, evaluation=ev))
            (ROOT/f'{name}.json').write_text(json.dumps(dict(selection=selection, seed=seed, curve=curve, checkpoints=evaluations)))
            print(json.dumps(dict(name=name, steps=t+1, material=np.mean([x['team_return'] for x in ev]))), flush=True)
    return dict(name=name, checkpoints=evaluations)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    protocol = dict(seeds=SEEDS, selection=['random', 'learned'], allow_self=False,
                    checkpoints=CHECKPOINTS, evaluation_worlds=list(range(3700000,3700005)),
                    seconds=1920, exploration='original pilot decay through 24000, then .05; no resets',
                    reward='own deliveries minus own service costs only',
                    mixing='actor i takes same role i from source (i+offset)%3; all three offsets, no selection by return',
                    scope='six continuous training paths; correlated checkpoints and mixes are not independent seeds',
                    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_facility.py',__file__]})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(run,[(m,s) for m in protocol['selection'] for s in SEEDS]))
    mixes=[]; references=[]
    for method in protocol['selection']:
        for steps in CHECKPOINTS:
            source=[np.load(ROOT/f'{method}_{s}_{steps}.npy') for s in SEEDS]
            for seed,q in zip(SEEDS,source):
                references.append(dict(selection=method,steps=steps,seed=seed,evaluation=[rollout(q,s,False,method).metrics() for s in range(3800000,3800005)]))
            for offset in range(3):
                q=np.stack([source[(i+offset)%3][i] for i in range(6)])
                ev=[rollout(q,s,False,method).metrics() for s in range(3800000,3800005)]
                mixes.append(dict(selection=method,steps=steps,offset=offset,evaluation=ev))
    (ROOT/'mixed.json').write_text(json.dumps(mixes))
    (ROOT/'matched_sources.json').write_text(json.dumps(references))
    (ROOT/'summary.json').write_text(json.dumps(rows))


if __name__=='__main__':main()
