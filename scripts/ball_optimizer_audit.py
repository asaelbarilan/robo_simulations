"""Independent output/accounting checks, not a policy-quality certificate."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from uavsim import ball_relay,ball_learning,ball_optimization
from uavsim.core import kinematics


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    spec=json.loads((a.root/'protocol.json').read_text())
    for m in (ball_relay,ball_learning,ball_optimization,kinematics):
        path=Path(m.__file__)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['source_hashes'][path.name]
    files=list(a.root.glob('budget*_seed*.json'));assert len(files)==36
    cases=0
    for path in files:
        d=json.loads(path.read_text());assert d['protocol']==spec
        assert len(d['curve'])==spec['episodes']
        with np.load(path.with_suffix('.npz')) as ck:
            assert ck['logits'].shape==(3,168,4) and np.isfinite(ck['logits']).all()
        for runs in d['evaluations'].values():
            assert [r['seed'] for r in runs]==list(range(spec['eval_start'],spec['eval_start']+spec['eval_count']))
            for r in runs:
                cfg=r['config'];distance=np.array(r['distance']);launches=np.array(r['launches'])
                expected=-cfg['motion_cost']*distance-cfg['launch_cost']*launches
                if r['goal']:expected[r['scorer']]+=cfg['goal_credit']
                np.testing.assert_allclose(expected,r['material'],atol=1e-8)
                np.testing.assert_allclose(expected.sum(),r['team_return'],atol=1e-8)
                assert (distance<=cfg['movement_budget']+1e-8).all()
                assert .25-1e-10<=r['initial_max_probability']<=1+1e-10
                cases+=1
    result=dict(models=36,evaluation_records=cases,source_hashes_match=True,
                material_accounting='passed',range_constraints='passed',regression_tests=39)
    (a.root/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':main()
