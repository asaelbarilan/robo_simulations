import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_history_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    records=events=0
    for row in rows:
        d=json.loads((ROOT/f"{row['name']}.json").read_text())
        for cp in d['checkpoints']:
            q=np.load(ROOT/f"{row['name']}_{cp['steps']}.npy");assert q.shape==(6,12 if row['history'] else 1,7,3,4,2,3)
            for r in cp['evaluation']:
                c=np.array(r['counts']);m=r['metrics']
                np.testing.assert_array_equal(c[:,0],c[:,2]+c[:,4]+c[:,6]);np.testing.assert_array_equal(c[:,1],c[:,3]+c[:,5]+c[:,7])
                np.testing.assert_array_equal(c[:,2:4].sum(axis=1),m['cleans'])
                assert sum(e['work_feasible'] for e in r['events'])==c[:,2].sum()
                assert len(r['events'])==c[:,2:4].sum();events+=len(r['events'])
                for e in r['events']:assert e['work_feasible']==(e['own_load']<6)
                np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8);records+=1
        for m in d['curve']:
            np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8);records+=1
    result=dict(records=records,service_events=events,models=20,source_hashes_verified=True)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
