import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path('examples/directed_history_mix_v1')
SOURCE=Path('examples/directed_history_controls_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    protocol=json.loads((ROOT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    records=events=0;roles={}
    for row in rows:
        d=json.loads((ROOT/f"{row['name']}.json").read_text());q=np.load(ROOT/f"{row['name']}.npy")
        for p,h in d['source_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
        group=roles.setdefault((row['selection'],row['steps']),np.zeros((6,5),dtype=int))
        for i,s in enumerate(d['role_sources']):
            assert s==1301+(i+row['offset'])%5;group[i,s-1301]+=1
            source=np.load(SOURCE/f"{row['selection']}_self0_seed{s}_{row['steps']}.npy")
            np.testing.assert_array_equal(q[i],source[i])
        for r in d['evaluation']:
            m=r['metrics'];c=np.array(r['counts'])
            np.testing.assert_allclose(m['material'],4*np.array(m['jobs'])-.4*np.array(m['cleans']),rtol=1e-10,atol=1e-8)
            np.testing.assert_array_equal(c[:,2:4].sum(axis=1),m['cleans'])
            assert len(r['events'])==sum(m['cleans']);events+=len(r['events']);records+=1
        assert np.isclose(row['material'],np.mean([x['metrics']['team_return'] for x in d['evaluation']]))
        baseline=[]
        for seed in range(1301,1306):
            original=json.loads((SOURCE/f"{row['selection']}_self0_seed{seed}.json").read_text())
            ev=next(c['evaluation'] for c in original['checkpoints'] if c['steps']==row['steps'])
            assert [x['metrics']['seed'] for x in ev]==[x['metrics']['seed'] for x in d['evaluation']]
            baseline.extend(x['metrics']['team_return'] for x in ev)
        assert np.isclose(row['source_mean'],np.mean(baseline))
    for g in roles.values():np.testing.assert_array_equal(g,np.ones((6,5),dtype=int))
    result=dict(mixed_teams=20,role_policy_equalities=120,balanced_role_source_reuse=True,matched_worlds=True,metric_records=records,service_events=events)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main()
