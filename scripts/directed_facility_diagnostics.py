import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_facility import DirectedWorld,choose,rollout,WAIT,WORK
from uavsim.persistent_facility import IDLE

ROOT=Path('examples/directed_facility_v1')


def skip_other(q,seed,allow,selection,actor):
    w=DirectedWorld(6,seed,allow);rng=np.random.default_rng(seed+800000)
    for _ in range(1920):
        a=np.full(6,WAIT)
        for i in np.flatnonzero(w.phase==IDLE):a[i],_=choose(q,w,i,rng,selection)
        if a[actor]>=2 and a[actor]-2!=actor:a[actor]=WORK
        w.step(a)
    return w


def run(row):
    q=np.load(ROOT/f"{row['name']}.npy");cases=[]
    for seed in range(3600000,3600003):
        baseline=rollout(q,seed,row['allow_self'],row['selection']);changes=[]
        for i in range(6):
            altered=skip_other(q,seed,row['allow_self'],row['selection'],i)
            d=baseline.total-altered.total
            changes.append(dict(actor=i,own=float(d[i]),others=float(d.sum()-d[i]),suppressed=altered.metrics()))
        cases.append(dict(world=seed,baseline=baseline.metrics(),changes=changes))
    return dict(name=row['name'],cases=cases)


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==12
    with ProcessPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,rows))
    (ROOT/'diagnostics.json').write_text(json.dumps(results,indent=2))
    for r in results:
        c=[v for x in r['cases'] for v in x['changes']]
        print(r['name'],'mutual',sum(x['own']>1e-6 and x['others']>1e-6 for x in c),'costly',sum(x['own']< -1e-6 and x['others']>1e-6 for x in c))


if __name__=='__main__':main()
