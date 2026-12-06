import json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_action_probe_v1')


def main():
    summary=json.loads((ROOT/'summary.json').read_text());assert len(summary)==144
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for path,h in protocol['hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    count=events=0
    for row in summary:
        d=json.loads((ROOT/f"{row['name']}.json").read_text());actor=d['actor']
        assert hashlib.sha256(Path(d['source']).read_bytes()).hexdigest()==d['source_hash']
        assert sum(c['found'] for c in d['cases'])==row['found']
        for c in d['cases']:
            if not c['found']:continue
            events+=1;assert c['initial_actions'][actor]==c['target']+2;assert c['target']!=actor
            for arm in c['arms'].values():
                for r in arm:
                    m=r['metrics'];np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8)
                    np.testing.assert_allclose(r['increment'],np.array(m['material'])-c['initial']['material'],atol=1e-8)
                    np.testing.assert_allclose(np.sum(m['transfers'],axis=1),m['removed']);count+=1
            for delta in c['differences']:
                service=next(r for r in c['arms']['service'] if r['horizon']==delta['horizon'])
                other=next(r for r in c['arms'][delta['alternative']] if r['horizon']==delta['horizon'])
                for metric in ['increment','discounted']:
                    v=np.array(service[metric])-other[metric]
                    assert np.isclose(delta[metric]['own'],v[actor]);assert np.isclose(delta[metric]['others'],v.sum()-v[actor])
                if delta['horizon']==1:
                    assert np.isclose(delta['increment']['own'],-.4)
                    assert np.isclose(delta['increment']['others'],0)
    result=dict(policy_hashes=144,searches=432,events=events,branch_metric_records=count,immediate_cost_verified=True,reported_differences_verified=True)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
