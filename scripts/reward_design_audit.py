import argparse,json,hashlib
from pathlib import Path
import numpy as np
from uavsim import reward_design,ball_relay,ball_learning,ball_optimization
from uavsim.core import kinematics


def check(r):
    c=r['config'];v=-c['motion_cost']*np.array(r['distance'])-c['launch_cost']*np.array(r['launches'])
    if r['goal']:v[r['scorer']]+=c['goal_credit']
    np.testing.assert_allclose(v,r['material'],atol=1e-8)
    np.testing.assert_allclose(v.sum(),r['team_return'],atol=1e-8)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    spec=json.loads((root/'protocol.json').read_text());tests=set(spec['test_seeds']);count=0;models=0;designs=0
    for module in (reward_design,ball_relay,ball_learning,ball_optimization,kinematics):
        path=Path(module.__file__);assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['source_hashes'][path.name]
    for path in root.glob('budget*.json'):
        r=json.loads(path.read_text());assert r['protocol']==spec
        if 'condition' in r:
            models+=1
            assert len(r['curve'])==r['episodes']
            with np.load(path.with_suffix('.npz')) as ck:assert ck['logits'].shape==(3,168,4) and np.isfinite(ck['logits']).all()
            for rows in r['evaluations'].values():
                assert {x['seed'] for x in rows}==tests
                for x in rows:check(x);count+=1
            training_start=10000*(r['seed']+50000)
            assert not tests.intersection(range(training_start,training_start+r['episodes']))
        else:
            designs+=1;previous=.5
            for h in r['history']:
                assert h['before']==previous
                grad=(h['high_fitness']-h['low_fitness'])/(h['high_alpha']-h['low_alpha'])
                np.testing.assert_allclose(grad,h['gradient'])
                np.testing.assert_allclose(np.clip(previous+.2*grad,0,1),h['after'])
                for key in ('low_details','high_details'):
                    v=h[key];validation={x['seed'] for x in v['validation']}
                    np.testing.assert_allclose(np.mean([x['team_return'] for x in v['validation']])/10,
                                               h['low_fitness' if key=='low_details' else 'high_fitness'])
                    assert not tests.intersection(validation)
                    training=range(v['inner_seed']*10000,v['inner_seed']*10000+v['episodes'])
                    assert not validation.intersection(training) and not tests.intersection(training)
                    for x in v['validation']:check(x);count+=1
                previous=h['after']
            assert previous==r['alpha']
    assert models==42 and designs==6
    result=dict(final_models=models,designs=designs,accounting_records=count,split_audit='passed',outer_update_audit='passed',source_hashes='matched')
    (root/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))


if __name__=='__main__':main()
