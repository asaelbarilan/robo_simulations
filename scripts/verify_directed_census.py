import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_service_census_v1')


def main():
    summary=json.loads((ROOT/'summary.json').read_text());assert len(summary)==144
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    decisions=events=worlds=0
    for row in summary:
        data=json.loads((ROOT/f"{row['name']}.json").read_text())
        assert hashlib.sha256(Path(data['source']).read_bytes()).hexdigest()==data['source_hash']
        for c in data['cases']:
            worlds+=1;counts=np.array(c['counts']);m=c['metrics']
            np.testing.assert_array_equal(counts[:,0],counts[:,2]+counts[:,4]+counts[:,6])
            np.testing.assert_array_equal(counts[:,1],counts[:,3]+counts[:,5]+counts[:,7])
            ev=np.zeros((6,2),dtype=int)
            for e in c['events']:
                assert e['work_feasible']==(e['own_load']<6);assert e['actor']!=e['recipient']
                ev[e['actor'],int(not e['work_feasible'])]+=1
            np.testing.assert_array_equal(ev,counts[:,2:4]);np.testing.assert_array_equal(ev.sum(axis=1),m['cleans'])
            np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8)
            assert c['focal_feasible_event']==bool(counts[row['actor'],2]>0)
            events+=len(c['events']);decisions+=int(counts[:,:2].sum())
    result=dict(worlds=worlds,events=events,decisions=decisions,policy_hashes=144,decision_partition_and_event_accounting=True)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
