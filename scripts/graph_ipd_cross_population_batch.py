"""Execute the fixed two-population compatibility protocol with frozen policies."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / 'docs/graph_ipd_cross_population20k_protocol.json'
plan = json.loads(PLAN_PATH.read_text())
p = argparse.ArgumentParser()
p.add_argument('--condition', choices=plan['conditions'], required=True)
args = p.parse_args()
for relative, digest in plan['checkpoint_sha256'].items():
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
evaluator = ROOT / 'scripts/graph_ipd_checkpoint_eval.py'
assert hashlib.sha256(evaluator.read_bytes()).hexdigest() == plan['evaluator_sha256']
directory = ROOT / 'examples' / f'graph_ipd_long_{args.condition}_v1'
batch = ROOT / 'examples' / f'graph_ipd_cross_population20k_{args.condition}_v1'
assert not batch.exists(), 'Do not overwrite or restart a running batch'
batch.mkdir()
(batch / 'protocol.json').write_text(PLAN_PATH.read_text())
completed = []
for case in plan['new_cases']:
    out = f'graph_ipd_cross20k_{args.condition}_{case["name"]}_v1'
    command = [sys.executable, str(evaluator), '--checkpoint',
               str(directory / f'policy_rep{case["primary"]}_round20000.pt'),
               '--mode', case['mode'], '--steps', str(plan['rounds']),
               '--seeds', ','.join(map(str, plan['worlds'])), '--out', out]
    if case['mode'] == 'mixed':
        command += ['--donor', str(directory / f'policy_rep{case["donor"]}_round20000.pt')]
    subprocess.run(command, check=True)
    audit = json.loads((ROOT / 'examples' / out / 'result.json').read_text())
    assert [w['seed'] for w in audit['worlds']] == plan['worlds']
    assert all(w['policy_unchanged'] for w in audit['worlds'])
    completed.append(dict(**case, output=out))
    (batch / 'progress.json').write_text(json.dumps(dict(cases=completed), indent=2))
    print(f'{args.condition}: {len(completed)}/{len(plan["new_cases"])} conditions complete', flush=True)
(batch / 'result.json').write_text(json.dumps(dict(status='completed', cases=completed), indent=2))
