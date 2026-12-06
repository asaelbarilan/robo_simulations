"""Fixed paired sensitivity study, not reproduction of author figures or RL."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from uavsim.exploration import ExplorationConfig, ExplorationModel

OUT = ROOT/'examples/anchor_warm_start_study_v1'


def main():
    assert not OUT.exists(), 'Never overwrite an existing study'
    config = ExplorationConfig()
    plan = dict(source='https://arxiv.org/html/2608.28409v1',
        status='Declared independent reconstruction sensitivity; not author reproduction',
        seeds=[1601, 1602, 1603], steps=15, iterations=4, optimizer='projected',
        conditions=['cold', 'warm_gaussian_002'], modes=['private', 'social'],
        config=config.__dict__, noise_std=.02,
        noise_rationale='Declared 10% of maximum waypoint displacement, not a recovered author value or tuned outcome',
        warm_rule='First round retains cold random-direction plan; then shift prior path, repeat tail, perturb free waypoints with iid Gaussian noise, project',
        paired_rule='Same initial state, config and first-round randomness; compare all seeds and retain both utility modes',
        limits=['Only 3 seeds and 15 execution rounds, not 50 trials or full paper duration',
                'Only representative value profile40/40/15/15, not all five published profiles',
                'Alpha/beta, optimization budget, quadrature and warm-start rule are reconstruction assumptions',
                'This contrasts shift-plus-noise against fresh random directions; it does not isolate the noise effect',
                'Social utilities prescribed, no RL or emergent altruistic preference',
                'Shared plans/history, no sampled agent loss, no UAV dynamics or safety controller'],
        module_sha256=hashlib.sha256((ROOT/'src/uavsim/exploration.py').read_bytes()).hexdigest())
    OUT.mkdir()
    (OUT/'plan.json').write_text(json.dumps(plan, indent=2))
    rows = []
    started = time.monotonic()
    for seed in plan['seeds']:
        for mode in plan['modes']:
            first_path = None
            for condition in plan['conditions']:
                warm = condition != 'cold'
                row = ExplorationModel(config).rollout(mode, seed, steps=plan['steps'],
                    optimizer='projected', iterations=plan['iterations'],
                    warm_start=warm, warm_noise_std=plan['noise_std'] if warm else 0.)
                paths = np.asarray(row['paths'])
                assert paths.shape == (16, 4, 2) and np.isfinite(paths).all()
                assert np.max(np.linalg.norm(np.diff(paths, axis=0), axis=-1)) <= .2+1e-8
                assert np.all(paths >= [-1.5-1e-8, -1.-1e-8]) and np.all(paths <= [1.5+1e-8, 1.+1e-8])
                if first_path is None:
                    first_path = paths[:2].copy()
                else:
                    assert np.array_equal(paths[:2], first_path), 'First executed step must match'
                row['condition'] = condition
                row['raw_executed_exposure'] = float(sum(row['exposure']))
                row['minimum_executed_pairwise_distance'] = float(min(
                    np.linalg.norm(paths[:, i]-paths[:, j], axis=-1).min()
                    for i in range(4) for j in range(i)))
                (OUT/f'{condition}_{mode}_{seed}.json').write_text(json.dumps(row, indent=2))
                rows.append(row)
                progress = dict(completed=len(rows), total=12, elapsed_seconds=time.monotonic()-started,
                                status='completed' if len(rows)==12 else 'running')
                (OUT/'progress.json').write_text(json.dumps(progress, indent=2))
                print(json.dumps(dict(**progress, seed=seed, mode=mode, condition=condition)), flush=True)
    keys = ['mean_uncertainty', 'raw_executed_exposure', 'value_weighted_exposure',
            'minimum_executed_pairwise_distance']
    contrasts = []
    for seed in plan['seeds']:
        for condition in plan['conditions']:
            pair = {r['mode']: r for r in rows if r['seed']==seed and r['condition']==condition}
            contrasts.append(dict(seed=seed, condition=condition,
                social_minus_private={key:pair['social'][key]-pair['private'][key] for key in keys}))
    assert len(rows)==12 and len(contrasts)==6
    assert hashlib.sha256((ROOT/'src/uavsim/exploration.py').read_bytes()).hexdigest()==plan['module_sha256']
    (OUT/'result.json').write_text(json.dumps(dict(status='Complete fixed sensitivity study',
        rows=rows, contrasts=contrasts, limits=plan['limits']), indent=2))
    print('ANCHOR_WARM_START_STUDY_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
