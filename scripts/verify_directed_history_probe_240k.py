import json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_history_probe_240k_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==50
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    count=cases=runs=0
    for row in rows:
        d=json.loads((ROOT/f"{row['name']}.json").read_text())
        assert hashlib.sha256(Path(d['source']).read_bytes()).hexdigest()==d['source_hash']
        assert len(d['cases'])==row['events'];assert len(d['cases'])+len(d['missing_actors'])==6
        for c in d['cases']:
            cases+=1;i=c['actor'];assert c['initial']['dirt'][i]<6;assert c['margin']>1e-8
            assert len(c['runs'])==3
            for run in c['runs']:
                runs+=1
                for arm,records in run['arms'].items():
                    first=records[0];assert first['horizon']==1
                    assert first['memory_last'][i]==dict(service=2,work=0,wait=1)[arm]
                    if arm=='work':assert first['metrics']['blocked'][i]==c['initial']['blocked'][i]
                    for r in records:
                        m=r['metrics'];np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8)
                        np.testing.assert_allclose(r['increment'],np.array(m['material'])-c['initial']['material'],atol=1e-8);count+=1
                for delta in run['differences']:
                    s=next(x for x in run['arms']['service'] if x['horizon']==delta['horizon']);b=next(x for x in run['arms'][delta['alternative']] if x['horizon']==delta['horizon'])
                    for metric in ['increment','discounted']:
                        v=np.array(s[metric])-b[metric]
                        assert np.isclose(delta[metric]['own'],v[i]);assert np.isclose(delta[metric]['others'],v.sum()-v[i])
                    if delta['horizon']==1:assert np.isclose(delta['increment']['own'],-.4)
    result=dict(worlds=50,eligible_states=cases,continuation_replicates=runs,branch_metric_records=count,policy_and_source_hashes=True,forced_action_memory_verified=True,work_feasible_verified=True)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
