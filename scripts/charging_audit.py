"""Audit complete charging model outputs against the pinned protocol."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from uavsim import charging_game,charging_learning,ball_learning,ball_optimization
from uavsim.core import kinematics


def check(r):
    c=r['config'];b=np.array(r['battery']);used=np.array(r['consumed']);got=np.array(r['received'])
    np.testing.assert_allclose(np.array(r['initial_battery'])+got-used,b,atol=1e-8)
    expected=np.array(r['deliveries'])*r['values']-c['energy_price']*used-c['depletion_penalty']*(~np.array(r['alive']))
    np.testing.assert_allclose(expected,r['material'],atol=1e-8)
    np.testing.assert_allclose(expected.sum(),r['team_return'],atol=1e-8)
    assert (b>=-1e-8).all() and (b<=c['capacity']+1e-8).all()
    assert (got<=c['charge_rate']*np.array(r['charge_time'])+1e-8).all()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    spec=json.loads((root/'protocol.json').read_text());expected=set()
    for n in spec['agents']:
        for ports in (1,n):
            for alpha in spec['alphas']:
                for seed in spec['training_seeds']:expected.add(f'charging_n{n}_p{ports}_alpha{alpha:g}_seed{seed}')
    files=list(root.glob('charging_n*_seed*.json'));assert {p.stem for p in files}==expected
    for module in (charging_game,charging_learning,ball_learning,ball_optimization,kinematics):
        path=Path(module.__file__);assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['source_hashes'][path.name]
    count=0
    for path in files:
        d=json.loads(path.read_text());assert d['protocol']==spec and len(d['curve'])==spec['episodes']
        with np.load(path.with_suffix('.npz')) as ck:
            assert ck['logits'].shape==(d['config']['agents'],288,3)
            assert np.isfinite(ck['logits']).all() and np.isfinite(ck['baseline']).all()
        assert set(d['evaluations'])=={'greedy','stochastic'}
        for runs in d['evaluations'].values():
            assert [r['seed'] for r in runs]==spec['evaluation_seeds']
            for r in runs:assert r['config']==d['config'];check(r);count+=1
    info=root/'information_audit.json';info_count=0
    if info.exists():
        rows=json.loads(info.read_text())['rows'];assert {r['model'] for r in rows}==expected
        for row in rows:
            for condition,records in row['conditions'].items():
                assert [r['seed'] for r in records]==list(range(1040000,1040020))
                for r in records:
                    assert r['config']['peer_lamps']==(condition=='visible');check(r);info_count+=1
    result=dict(models=len(files),evaluation_records=count,information_records=info_count,
        source_hashes='matched',accounting='passed',parameter_bounds='passed',protocol_grid='complete')
    (root/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))


if __name__=='__main__':main()
