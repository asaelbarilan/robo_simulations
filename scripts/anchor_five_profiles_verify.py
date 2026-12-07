"""Independent metric reconstruction from saved paths; never analyse partial effects."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/anchor_five_profiles_v5'


def kernel(query,samples):
    return np.exp(-np.square(query[:,None,:]-samples[None,:,:]).sum(-1)/.02)


def reconstruct(row,plan):
    p=np.asarray(row['paths'],dtype=float)
    assert p.shape==(plan['steps']+1,4,2) and np.isfinite(p).all()
    np.testing.assert_array_equal(p[0],[[-1,0],[1,0],[0,.5],[0,-.5]])
    assert np.all(p>=[-1.5-1e-8,-1-1e-8]) and np.all(p<=[1.5+1e-8,1+1e-8])
    assert np.linalg.norm(np.diff(p,axis=0),axis=2).max()<=.2+1e-8
    exposure=np.zeros(4)
    for t in range(1,len(p)):
        known=sum(np.exp(-np.square(p[t]-center).sum(1)/(2*sigma**2))
                  for center,sigma in [(np.array([.5,.5]),.3),(np.array([-.5,-.3]),.5)])
        exposure+=known+plan['beta']*np.exp(-kernel(p[t],p[:t].reshape(-1,2)).sum(1))
    x=-1.5+(np.arange(40)+.5)*3/40
    y=-1+(np.arange(40)+.5)*2/40
    grid=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    uncertainty=float(np.exp(-kernel(grid,p.reshape(-1,2)).sum(1)).mean())
    separation=float(min(np.linalg.norm(p[:,i]-p[:,j],axis=1).min()
                         for i in range(4) for j in range(i)))
    expected=dict(mean_uncertainty=uncertainty,raw_executed_exposure=float(exposure.sum()),
                  value_weighted_exposure=float(np.asarray(row['values'])@exposure),
                  minimum_executed_pairwise_distance=separation)
    np.testing.assert_allclose(row['exposure'],exposure,rtol=0,atol=1e-9)
    for key,val in expected.items():
        np.testing.assert_allclose(row[key],val,rtol=0,atol=1e-8,err_msg=key)
    return expected


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-ready',action='store_true')
    args=parser.parse_args()
    provenance=json.loads((OUT/'provenance.json').read_text())
    inheritance=provenance['inherited_completed_rows']
    assert inheritance['directory']=='anchor_five_profiles_v4'
    assert len(inheritance['hashes'])==138
    for name,expected_hash in inheritance['hashes'].items():
        original=ROOT/'examples'/inheritance['directory']/name
        assert hashlib.sha256(original.read_bytes()).hexdigest()==expected_hash
        assert json.loads((OUT/name).read_text())==json.loads(original.read_text())
    plan=provenance['protocol']
    files=list(OUT.glob('profile*.json'))
    expected={(i,seed,mode) for i in range(5)
              for seed in range(plan['seeds']['start_inclusive'],plan['seeds']['stop_exclusive'])
              for mode in plan['modes']}
    if not args.verify_ready:
        assert (OUT/'result.json').exists(), 'Wait for complete study'
        assert len(files)==plan['total_rollouts']==500
    seen=set(); rows=[]
    for path in files:
        row=json.loads(path.read_text())
        i=plan['profiles'].index(row['values'])
        identity=(i,row['seed'],row['mode'])
        assert identity in expected and identity not in seen
        assert path.name==f'profile{i}_{row["mode"]}_{row["seed"]}.json'
        seen.add(identity)
        reconstruct(row,plan)
        rows.append(row)
    if not args.verify_ready:
        assert seen==expected
        result=json.loads((OUT/'result.json').read_text())
        for entry in result['summaries']:
            pair={mode:sorted([r for r in rows if r['values']==entry['values'] and r['mode']==mode],
                              key=lambda r:r['seed']) for mode in plan['modes']}
            for metric in plan['metrics']:
                values={mode:np.array([r[metric] for r in pair[mode]]) for mode in plan['modes']}
                values['paired_social_minus_private']=values['social']-values['private']
                for label,v in values.items():
                    reported=entry['metrics'][metric][label]
                    np.testing.assert_allclose([reported['mean'],reported['standard_error']],
                        [v.mean(),v.std(ddof=1)/np.sqrt(50)],rtol=0,atol=1e-10)
    print(json.dumps(dict(status='Independent path-derived metrics verified',count=len(rows),
        complete=seen==expected,partial_outcome_analysis=False,
        provenance_sha256=hashlib.sha256((OUT/'provenance.json').read_bytes()).hexdigest())))


if __name__=='__main__':main()
