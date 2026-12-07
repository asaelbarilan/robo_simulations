"""Run all published Figure2 profiles with explicitly reconstructed settings."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from uavsim.exploration import ExplorationConfig, ExplorationModel

PLAN_PATH = ROOT / 'docs/anchor_five_profiles_protocol.json'
PLAN = json.loads(PLAN_PATH.read_text())
OUT = ROOT / 'examples/anchor_five_profiles_v4'
PARENT = ROOT / 'examples/anchor_five_profiles_v2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def validate(row, profile, mode, seed):
    assert row['values'] == profile and row['mode'] == mode and row['seed'] == seed
    paths = np.asarray(row['paths'])
    assert paths.shape == (PLAN['steps'] + 1, 4, 2) and np.isfinite(paths).all()
    assert np.max(np.linalg.norm(np.diff(paths, axis=0), axis=-1)) <= .2 + 1e-8
    assert np.all(paths >= [-1.5-1e-8, -1-1e-8]) and np.all(paths <= [1.5+1e-8, 1+1e-8])
    assert all(a['final_score'] >= a['initial_score'] - 1e-8 for sweep in row['choices'] for a in sweep)
    assert np.isclose(row['raw_executed_exposure'], sum(row['exposure']))
    assert np.isclose(row['value_weighted_exposure'], np.asarray(profile) @ row['exposure'])
    assert all(np.isfinite(row[k]) for k in PLAN['metrics'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source = ROOT / 'src/uavsim/exploration.py'
    provenance = dict(protocol_sha256=digest(PLAN_PATH), module_sha256=digest(source),
                      runner_sha256=digest(Path(__file__)), protocol=PLAN)
    parent_provenance = json.loads((PARENT/'provenance.json').read_text())
    parent_source = PARENT/'exploration_source.py'
    assert digest(parent_source) == parent_provenance['module_sha256']
    fallback = "from .projection import project_with_certificate\n        projected, _ = project_with_certificate(path, position, self.config.step, self.low, self.high)\n        return projected"
    assert source.read_text().replace(fallback, "raise RuntimeError('Trajectory projection did not converge')") == parent_source.read_text()
    ignored = {'revision', 'projection_iteration_cap'}
    assert {k:v for k,v in PLAN.items() if k not in ignored} == {k:v for k,v in parent_provenance['protocol'].items() if k not in ignored}
    inherited = {p.name:digest(p) for p in sorted(PARENT.glob('profile*.json'))}
    assert len(inherited) == 50
    provenance['inherited_completed_rows'] = dict(directory=PARENT.name, hashes=inherited,
        reason='Only failure branch changed; completed deterministic calls never reach the fallback')
    import scipy
    provenance['fallback'] = dict(source_sha256=digest(ROOT/'src/uavsim/projection.py'), scipy_version=scipy.__version__)
    if OUT.exists():
        assert args.resume, 'Existing study requires explicit --resume'
        assert json.loads((OUT / 'provenance.json').read_text()) == provenance
        assert not (OUT / 'result.json').exists(), 'Study already complete'
    else:
        OUT.mkdir()
        save(OUT / 'provenance.json', provenance)
    rows = []
    start = time.monotonic()
    for pi, profile in enumerate(PLAN['profiles']):
        for seed in range(PLAN['seeds']['start_inclusive'], PLAN['seeds']['stop_exclusive']):
            for mode in PLAN['modes']:
                path = OUT / f'profile{pi}_{mode}_{seed}.json'
                if path.exists():
                    row = json.loads(path.read_text())
                elif path.name in inherited:
                    row = json.loads((PARENT/path.name).read_text())
                    validate(row, profile, mode, seed)
                    save(path, row)
                else:
                    config = ExplorationConfig(values=tuple(profile), alpha=PLAN['alpha'], beta=PLAN['beta'])
                    row = ExplorationModel(config).rollout(mode, seed, steps=PLAN['steps'],
                        optimizer='projected', iterations=PLAN['iterations'],
                        warm_start=PLAN['warm_start'], warm_noise_std=PLAN['warm_noise_std'])
                    positions = np.asarray(row['paths'])
                    row.update(values=profile, raw_executed_exposure=float(sum(row['exposure'])),
                        minimum_executed_pairwise_distance=float(min(
                            np.linalg.norm(positions[:, i]-positions[:, j], axis=-1).min()
                            for i in range(4) for j in range(i))))
                    validate(row, profile, mode, seed)
                    save(path, row)
                validate(row, profile, mode, seed)
                prior = ROOT / 'examples/anchor_five_profiles_v1' / path.name
                if prior.exists():
                    assert row == json.loads(prior.read_text()), 'Projection cap change must preserve completed v1 cases'
                rows.append(row)
                progress = dict(status='running', completed=len(rows), total=PLAN['total_rollouts'],
                    profile=pi, seed=seed, mode=mode, current_process_elapsed_seconds=time.monotonic()-start)
                save(OUT / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
    assert digest(source) == provenance['module_sha256']
    assert digest(ROOT/'src/uavsim/projection.py') == provenance['fallback']['source_sha256']
    summaries = []
    for profile in PLAN['profiles']:
        paired = {mode: sorted([r for r in rows if r['values']==profile and r['mode']==mode],
                               key=lambda r:r['seed']) for mode in PLAN['modes']}
        assert all(len(v)==50 for v in paired.values())
        stats = {}
        for key in PLAN['metrics']:
            arrays = {mode: np.array([r[key] for r in paired[mode]]) for mode in PLAN['modes']}
            arrays['paired_social_minus_private'] = arrays['social']-arrays['private']
            stats[key] = {name: dict(mean=float(v.mean()), standard_error=float(v.std(ddof=1)/np.sqrt(50)))
                          for name,v in arrays.items()}
        summaries.append(dict(values=profile, metrics=stats))
    save(OUT / 'result.json', dict(status='Complete declared reconstruction, not exact paper replication',
        completed=len(rows), summaries=summaries, limits=PLAN['limits']))
    save(OUT / 'progress.json', dict(status='completed', completed=len(rows), total=PLAN['total_rollouts']))


if __name__ == '__main__':
    main()
