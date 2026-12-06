import hashlib,json
from pathlib import Path
import numpy as np
import sklearn
from partner_prediction_probe import collect

ROOT=Path('examples/partner_information_v1')


def main():
    p=json.loads((ROOT/'prediction_protocol.json').read_text())
    assert hashlib.sha256(Path('scripts/partner_prediction_probe.py').read_bytes()).hexdigest()==p['source_hash']
    assert not set(p['train_worlds'])&set(p['test_worlds'])
    data=json.loads((ROOT/'prediction_dataset.json').read_text())
    for row in data:
        x=row['features'];assert len(x)==7 and sum(x[3:])==5
        assert 0<=x[0]<42 and x[1] in (0,1,2) and 0<=x[2]<12
        assert row['label'] in (0,1)
    regenerated=collect(1101,3100000)
    assert regenerated==[r for r in data if r['source']==1101 and r['world']==3100000]
    results=json.loads((ROOT/'prediction_results.json').read_text())
    assert len(results)==20
    for r in results:
        train=[d for d in data if d['source']!=r['heldout'] and d['world'] in p['train_worlds']]
        test=[d for d in data if d['source']==r['heldout'] and d['world'] in p['test_worlds']]
        assert len(train)==r['n_train'] and len(test)==r['n_test']
        y=np.array([d['label'] for d in test])
        if r['model']=='prevalence':prob=np.full(len(y),np.mean([d['label'] for d in train]))
        else:
            z=np.load(ROOT/f"fold{r['heldout']}_{r['model']}.npz")
            np.testing.assert_array_equal(y,z['truth']);prob=z['probability']
        assert abs(float(np.mean((prob-y)**2))-r['brier'])<1e-12
    audit=dict(dataset_rows=len(data),folds=5,metric_checks=20,world_regeneration='exact',
               split_checks='team and world disjoint',sklearn=sklearn.__version__,numpy=np.__version__,goal_status='active')
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit))


if __name__=='__main__':main()
