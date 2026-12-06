import hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from uavsim.directed_service_census import census

ROOT=Path('examples/directed_service_census_v1')


def run(row):
    source=json.loads((Path('examples/directed_action_probe_v1')/f"{row['name']}.json").read_text())
    path=Path(source['source']);q=np.load(path)
    cases=[census(q,s,row['selection'],row['actor']) for s in range(4100000,4100003)]
    result=dict(**row,source=str(path),source_hash=hashlib.sha256(path.read_bytes()).hexdigest(),cases=cases)
    (ROOT/f"{row['name']}.json").write_text(json.dumps(result))
    return dict(name=row['name'],selection=row['selection'],seed=row['seed'],actor=row['actor'],new_high=row['new_high'],partners_high=row['partners_high'],focal_feasible_worlds=sum(c['focal_feasible_event'] for c in cases),focal_services=sum(sum(e['actor']==row['actor'] for e in c['events']) for c in cases),all_services=sum(len(c['events']) for c in cases),all_feasible_services=sum(sum(e['work_feasible'] for e in c['events']) for c in cases))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=json.loads(Path('examples/directed_action_probe_v1/summary.json').read_text());assert len(rows)==144
    protocol=dict(source='all 144 prior factorial checkpoints; no performance selection',worlds=list(range(4100000,4100003)),steps=3840,
        decision_count_columns=['feasible','blocked','feasible_service','blocked_service','feasible_work','blocked_work','feasible_wait','blocked_wait'],
        followup='first focal service with own work feasible gets matched SERVICE/WORK/WAIT branches; if none, no forced action',
        scope='all actors all decisions, not only first service; focal newcomers separated from experienced partners',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['src/uavsim/directed_service_census.py','src/uavsim/directed_action_probe.py','src/uavsim/directed_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));done=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(run,rows):
            done.append(r);(ROOT/'summary.json').write_text(json.dumps(done,indent=2));print(json.dumps(dict(done=len(done),**r)),flush=True)


if __name__=='__main__':main()
