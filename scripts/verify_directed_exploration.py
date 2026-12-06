import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_low_exploration_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==72
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    count=0
    for row in rows:
        data=json.loads((ROOT/f"{row['name']}.json").read_text())
        folder='directed_adaptation_v1' if row['initialization']=='reset' else 'directed_retained_control_v1'
        name=f"{row['selection']}_{row['seed']}_actor{row['actor']}_adapting"
        matched=json.loads((Path('examples')/folder/f'{name}.json').read_text())
        assert data['before']==matched['before']
        assert data['curve'][0]['seed']==matched['curve'][0]['seed']
        for m in data['curve']+data['before']+data['after']:
            np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8)
            np.testing.assert_allclose(np.sum(m['transfers'],axis=1),m['removed'])
            np.testing.assert_array_equal(np.diag(m['transfers']),np.zeros(6));count+=1
        delta=np.mean([np.array(a['material'])-b['material'] for a,b in zip(data['after'],data['before'])],axis=0)
        assert np.isclose(row['own_change'],delta[row['actor']])
        assert np.isclose(row['others_change'],delta.sum()-delta[row['actor']])
    result=dict(records=count,source_hashes_verified=True,summary_deltas_verified=72,paired_source_evaluations_and_world_seeds=72)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
