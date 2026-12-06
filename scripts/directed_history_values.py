"""Distinguish a learned service preference from tie-breaking in sparse contexts."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_history import Memory
from uavsim.directed_facility import DirectedWorld,choose,keys_and_values,WAIT
from uavsim.persistent_facility import IDLE

ROOT=Path('examples/directed_history_v1')


def run(row):
    data=json.loads((ROOT/f"{row['name']}.json").read_text());results=[]
    for cp in data['checkpoints']:
        q=np.load(ROOT/f"{row['name']}_{cp['steps']}.npy")
        for stored in cp['evaluation']:
            seed=stored['metrics']['seed'];w=DirectedWorld(6,seed,False);mem=Memory(6,row['history']);rng=np.random.default_rng(seed+800000);events=[]
            for _ in range(stored['metrics']['seconds']):
                a=np.full(6,WAIT)
                for i in np.flatnonzero(w.phase==IDLE):
                    context=mem.context(w,i);a[i],_=choose(q[:,context],w,i,rng,row['selection'])
                    if a[i]>=2 and w.dirt[i]<6:
                        _,values,actions=keys_and_values(q[:,context],w,i)
                        service=float(values[2:].mean()) if row['selection']=='random' else float(values[np.flatnonzero(actions==a[i])[0]])
                        margin=service-max(float(values[0]),float(values[1]))
                        events.append(dict(time=w.time,actor=int(i),recipient=int(a[i]-2),context=context,own_load=float(w.dirt[i]),work_value=float(values[0]),wait_value=float(values[1]),service_decision_value=service,margin=margin,strict_service_preference=margin>1e-8,all_values_zero=bool(np.all(values==0))))
                    mem.start(w,i,a[i])
                w.step(a)
            assert w.metrics()==stored['metrics']
            expected=sum(e['work_feasible'] for e in stored['events']);assert len(events)==expected
            results.append(dict(steps=cp['steps'],world=seed,events=events))
    return dict(name=row['name'],selection=row['selection'],history=row['history'],seed=row['seed'],cases=results)


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    with ProcessPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,rows))
    (ROOT/'action_values.json').write_text(json.dumps(results))
    for method in ['random','learned']:
        for steps in [30000,120000]:
            events=[e for r in results if r['selection']==method and r['history'] for c in r['cases'] if c['steps']==steps for e in c['events']]
            print(method,steps,'events',len(events),'strict',sum(e['strict_service_preference'] for e in events),'zero',sum(e['all_values_zero'] for e in events),'initial_context',sum(e['context']==10 for e in events))


if __name__=='__main__':main()
