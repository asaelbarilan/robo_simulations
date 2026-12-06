"""Require bit-identical baseline traces before interpreting RNG interventions."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--run', required=True)
args = parser.parse_args()
assert Path(args.run).name == args.run and args.run.startswith('socialjax_private_')
base = Path(__file__).resolve().parents[1] / 'examples' / args.run
original = base / 'eval'
instrumented = base / 'eval_rng_independent'
reference = json.loads((original / 'cleanup.json').read_text())
control = json.loads((instrumented / 'cleanup.json').read_text())
for key in ['checkpoint_sha256', 'source_commit', 'seeds', 'steps_per_episode', 'task']:
    assert reference[key] == control[key]
assert reference['task'] == 'cleanup'
assert len(reference['rows']) == len(control['rows']) == 16
assert [(r['seed'],r['policy']) for r in reference['rows']] == [(r['seed'],r['policy']) for r in control['rows']]
count = 0
for row, other in zip(reference['rows'], control['rows']):
    for key in ['returns_by_agent', 'clean_actions_by_agent', 'requested_clean_actions_by_agent', 'completed_episodes']:
        assert row[key] == other[key]
    filename = f"cleanup_{row['seed']}_{row['policy']}.npz"
    with np.load(original / filename) as before, np.load(instrumented / filename) as after:
        assert set(after.files) == set(before.files) | {'environment_keys'}
        for key in before.files:
            assert np.array_equal(before[key], after[key]), (filename, key)
        assert after['environment_keys'].shape == (1000, 2)
        assert after['environment_keys'].dtype == np.uint32
    count += 1
result = dict(status='passed', identical_episode_traces=count,
              checkpoint_sha256=reference['checkpoint_sha256'],
              reference_result_sha256=hashlib.sha256((original / 'cleanup.json').read_bytes()).hexdigest(),
              instrumented_result_sha256=hashlib.sha256((instrumented / 'cleanup.json').read_bytes()).hexdigest(),
              scope='Exact original rewards, actions, intended actions and done flags for initial and trained policies in all eight worlds. Added environment RNG trace only.')
(instrumented / 'identity_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
