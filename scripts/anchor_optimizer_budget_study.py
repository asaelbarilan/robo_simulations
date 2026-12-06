"""Declared optimizer-budget sensitivity of the anchor reconstruction, not RL."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from uavsim.exploration import ExplorationConfig, ExplorationModel

OUT = ROOT / 'examples/anchor_optimizer_budget_v1'


def main():
    assert not OUT.exists(), 'Never overwrite an existing study'
    source = ROOT / 'src/uavsim/exploration.py'
    config = ExplorationConfig()
    plan = dict(seeds=[1601, 1602, 1603], iterations=[4, 16, 64],
                modes=['private', 'social'], steps=15, warm_start=True, noise_std=.02,
                config=config.__dict__, module_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                source='https://arxiv.org/html/2608.28409v1',
                status='Declared numerical sensitivity, not author figure reproduction',
                selection='All seeds, budgets and utility modes retained; no outcome-based stopping',
                limits=['One sequential agent sweep per execution step; larger inner budget does not establish Nash convergence',
                        'Same three previously inspected seeds: exploratory sensitivity, not untouched confirmation',
                        'Warm shift, noise and optimizer parameters are reconstruction choices',
                        'Only one value profile and 15 execution steps; not full published experiment',
                        'Social utility prescribed; no learning or evidence of emergent preference'])
    OUT.mkdir()
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2))
    rows = []
    start = time.monotonic()
    for budget in plan['iterations']:
        for seed in plan['seeds']:
            for mode in plan['modes']:
                row = ExplorationModel(config).rollout(mode, seed, steps=15, optimizer='projected',
                    iterations=budget, warm_start=True, warm_noise_std=.02)
                if budget == 4:
                    old = json.loads((ROOT / f'examples/anchor_warm_start_study_v1/warm_gaussian_002_{mode}_{seed}.json').read_text())
                    assert all(row[key] == old[key] for key in row), 'Four-iteration result must exactly reproduce the prior run'
                paths = np.asarray(row['paths'])
                assert paths.shape == (16, 4, 2) and np.isfinite(paths).all()
                assert np.max(np.linalg.norm(np.diff(paths, axis=0), axis=-1)) <= .2 + 1e-8
                assert np.all(paths >= [-1.5-1e-8, -1.-1e-8]) and np.all(paths <= [1.5+1e-8, 1.+1e-8])
                for sweep in row['choices']:
                    for agent in sweep:
                        assert agent['final_score'] >= agent['initial_score'] - 1e-8
                row['iterations'] = budget
                row['raw_executed_exposure'] = float(sum(row['exposure']))
                row['minimum_executed_pairwise_distance'] = float(min(
                    np.linalg.norm(paths[:, i]-paths[:, j], axis=-1).min() for i in range(4) for j in range(i)))
                (OUT / f'iterations{budget}_{mode}_{seed}.json').write_text(json.dumps(row, indent=2))
                rows.append(row)
                progress = dict(completed=len(rows), total=18, elapsed_seconds=time.monotonic()-start,
                                iterations=budget, seed=seed, mode=mode, status='running')
                (OUT / 'progress.json').write_text(json.dumps(progress, indent=2))
                print(json.dumps(progress), flush=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == plan['module_sha256']
    keys = ['mean_uncertainty', 'raw_executed_exposure', 'value_weighted_exposure', 'minimum_executed_pairwise_distance']
    contrasts = []
    for budget in plan['iterations']:
        for seed in plan['seeds']:
            pair = {r['mode']: r for r in rows if r['iterations']==budget and r['seed']==seed}
            contrasts.append(dict(iterations=budget, seed=seed,
                social_minus_private={k: pair['social'][k]-pair['private'][k] for k in keys}))
    (OUT / 'result.json').write_text(json.dumps(dict(status='Complete declared budget sensitivity',
        rows=rows, contrasts=contrasts, limits=plan['limits']), indent=2))
    (OUT / 'progress.json').write_text(json.dumps(dict(status='completed', completed=18, total=18,
        elapsed_seconds=time.monotonic()-start), indent=2))
    print('ANCHOR_OPTIMIZER_BUDGET_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
