import json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_history_controls_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    records=events=prefixes=0
    for row in rows:
        d=json.loads((ROOT/f"{row['name']}.json").read_text())
        if not row['allow_self']:
            source=Path('examples/directed_history_v1')/f"{row['selection']}_history1_seed{row['seed']}"
            old=json.loads(source.with_suffix('.json').read_text())
            assert d['curve'][:len(old['curve'])]==old['curve']
            np.testing.assert_array_equal(np.load(ROOT/f"{row['name']}_120000.npy"),np.load(str(source)+'_120000.npy'));prefixes+=1
        metrics=list(d['curve'])
        for cp in d['checkpoints']:
            for r in cp['evaluation']:
                m=r['metrics'];c=np.array(r['counts']);metrics.append(m)
                np.testing.assert_array_equal(c[:,0],c[:,2]+c[:,4]+c[:,6]);np.testing.assert_array_equal(c[:,1],c[:,3]+c[:,5]+c[:,7])
                np.testing.assert_array_equal(c[:,2:4].sum(axis=1),m['cleans'])
                assert len(r['events'])==sum(m['cleans']);events+=len(r['events'])
                for e in r['events']:
                    assert e['self_service']==(e['actor']==e['recipient'])
                    assert e['strict']==(e['margin']>1e-8)
                    assert e['work_feasible']==(e['own_load']<6)
                    if not row['allow_self']:assert not e['self_service']
        for m in metrics:
            np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8)
            np.testing.assert_allclose(np.sum(m['transfers'],axis=1),m['removed']);records+=1
    result=dict(records=records,events=events,exact_120k_policy_and_trajectory_prefixes=prefixes,source_hashes=True)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
