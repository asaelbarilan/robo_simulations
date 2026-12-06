"""Execute all fixed states/futures; resume only verified complete evaluations."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import runpy
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--condition', choices=['original', 'corrected'], required=True)
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
protocol = json.loads((ROOT/'docs/graph_ipd_repeated_future_protocol.json').read_text())
checkpoint = ROOT/f'examples/graph_ipd_long_{args.condition}_v1/policy_rep0_round20000.pt'
sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
out = ROOT/f'examples/graph_ipd_repeated_future_{args.condition}_v1'
out.mkdir(exist_ok=True)
recorded = dict(**protocol, condition=args.condition, checkpoint_sha256=sha)
if (out/'protocol.json').exists():
    assert json.loads((out/'protocol.json').read_text()) == recorded
else:
    (out/'protocol.json').write_text(json.dumps(recorded, indent=2))
records = []
started = time.monotonic()
for agent in protocol['agent_ids']:
    for world in protocol['worlds']:
        for future in protocol['future_indices']:
            fork_seed = 20000 + (agent*4+world-10000)*8 + future
            for action in protocol['actions']:
                name = f'graph_ipd_rf_{args.condition}_a{agent}_w{world}_f{future}_c{action}_v1'
                target = ROOT/'examples'/name
                if not (target/'result.json').exists():
                    assert not target.exists(), f'Incomplete case requires inspection; never overwrite: {target}'
                    sys.argv = [str(ROOT/'scripts/graph_ipd_future_eval.py'), '--future-seed', str(fork_seed),
                        '--checkpoint', str(checkpoint), '--mode', 'self', '--steps', str(protocol['total_rounds']),
                        '--seeds', str(world), '--out', name, '--intervene-agent', str(agent),
                        '--intervene-round', str(protocol['intervention_round']), '--intervene-action', str(action)]
                    runpy.run_path(sys.argv[0], run_name='__main__')
                    gc.collect()
                result = json.loads((target/'result.json').read_text())
                case_protocol = json.loads((target/'protocol.json').read_text())
                assert case_protocol['checkpoint_sha256'] == sha and case_protocol['steps'] == 1100
                assert case_protocol['future_control']['future_seed'] == fork_seed
                assert case_protocol['seeds'] == [world] and not case_protocol['learning']
                assert len(result['worlds']) == 1 and result['worlds'][0]['policy_unchanged']
                records.append(dict(agent=agent, world=world, future=future, fork_seed=fork_seed, action=action, output=name))
                progress = dict(completed=len(records), total=512, status='running',
                                elapsed_seconds=time.monotonic()-started, cases=records)
                tmp = out/'progress.tmp'; tmp.write_text(json.dumps(progress, indent=2)); tmp.replace(out/'progress.json')
                print(f'{args.condition}: completed {len(records)}/512 future branches', flush=True)
assert len(records) == 512
(out/'result.json').write_text(json.dumps(dict(status='complete', cases=records), indent=2))
print('REPEATED_FUTURE_CONDITION_COMPLETE', args.condition, flush=True)
