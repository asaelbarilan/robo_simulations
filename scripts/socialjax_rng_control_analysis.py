"""Audit the single-checkpoint RNG control, retaining initial-policy controls."""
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
paths = {mode:base / f'eval_rng_{mode}' for mode in ['independent', 'shared']}
proof = json.loads((paths['independent'] / 'identity_verification.json').read_text())
assert proof['status'] == 'passed' and proof['identical_episode_traces'] == 16
assert proof['reference_result_sha256'] == hashlib.sha256((base/'eval/cleanup.json').read_bytes()).hexdigest()
assert proof['instrumented_result_sha256'] == hashlib.sha256((paths['independent']/'cleanup.json').read_bytes()).hexdigest()
records = {mode:json.loads((path/'cleanup.json').read_text()) for mode,path in paths.items()}
for key in ['checkpoint_sha256','source_commit','task','seeds','steps_per_episode']:
    assert records['independent'][key] == records['shared'][key]
assert records['shared']['checkpoint_sha256'] == hashlib.sha256((base/'cleanup_params.msgpack').read_bytes()).hexdigest()
assert records['shared']['seeds'] == list(range(27001,27009))
assert records['shared']['steps_per_episode'] == 1000
labels = [r['policy'] for r in records['shared']['rows'][:2]]
assert labels[0] == 'initial' and labels[1].startswith('trained_')
assert [(r['seed'],r['policy']) for r in records['independent']['rows']] == [(r['seed'],r['policy']) for r in records['shared']['rows']]
assert len(records['shared']['rows']) == 16
rows = []
for world in records['shared']['seeds']:
    for label in labels:
        values, traces = {}, {}
        for mode,path in paths.items():
            with np.load(path/f'cleanup_{world}_{label}.npz') as z:
                trace = {k:z[k].copy() for k in z.files}
            assert trace['rewards'].shape == trace['actions'].shape == (1000,7)
            assert np.flatnonzero(trace['dones']).tolist() == [999]
            assert np.isfinite(trace['rewards']).all()
            record = next(r for r in records[mode]['rows'] if r['seed']==world and r['policy']==label)
            returns = trace['rewards'].sum(0)
            assert np.array_equal(returns,record['returns_by_agent'])
            assert np.array_equal((trace['actions']==8).sum(0),record['clean_actions_by_agent'])
            agreement = np.mean([np.mean(trace['actions'][:,i]==trace['actions'][:,j]) for i in range(7) for j in range(i)])
            values[mode] = dict(returns_by_agent=returns.tolist(),team_return=float(returns.sum()),mean_pairwise_action_agreement=float(agreement))
            traces[mode] = trace
        assert np.array_equal(traces['independent']['environment_keys'],traces['shared']['environment_keys'])
        rows.append(dict(world=world,policy=label,conditions=values,
                         return_delta_by_agent=(np.asarray(values['shared']['returns_by_agent'])-values['independent']['returns_by_agent']).tolist()))
summary = {}
for label in labels:
    selected = [r for r in rows if r['policy']==label]
    summary[label] = {mode:dict(mean_team_return=float(np.mean([r['conditions'][mode]['team_return'] for r in selected])),
                               mean_pairwise_action_agreement=float(np.mean([r['conditions'][mode]['mean_pairwise_action_agreement'] for r in selected])))
                      for mode in paths}
result = dict(status='Single-checkpoint paired sampling control; not complete six-checkpoint study',rows=rows,summary=summary,
              verified=dict(identical_baseline_traces=16,identical_environment_key_sequences=16,frozen_checkpoint_sha256=records['shared']['checkpoint_sha256']),
              limits=['One trained population; eight worlds are not independent training seeds','Shared sampling randomness is a coordination assumption, not evidence of autonomous altruistic preferences','Initial-policy comparison must be retained: gains from the sampler alone are not learned helping','Joint action correlation control, not bitwise reproduction of batched training'])
(paths['shared']/'paired_analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
