"""Run all three declared seeds at a fixed budget; retain initialization controls."""
from pathlib import Path
import argparse
import gc
import json
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--budget',type=int,choices=[800000,8000000],required=True)
args = parser.parse_args()
out = ROOT / f'examples/socialjax_rng_control_{args.budget}_v1'
out.mkdir(exist_ok=True)
plan = dict(budget=args.budget,seeds=[30,31,32],worlds=list(range(27001,27009)),
            selection='All declared final checkpoints; no return-based choice',
            protocol='../../docs/socialjax_cleanup_reward_discovery_audit.json',
            conditions=['independent exact-replay control','shared action-key control'],
            policies=['initial','trained'],
            limitations=['Three training seeds; eight evaluation worlds are not eight training seeds',
                         'Shared randomness is an explicit coordination assumption',
                         'No intrinsic altruistic motivation inference'])
planpath = out/'plan.json'
if planpath.exists():
    assert json.loads(planpath.read_text()) == plan
else:
    planpath.write_text(json.dumps(plan,indent=2))
# Readiness is checked for every declared checkpoint before launching any job.
for seed in plan['seeds']:
    assert (ROOT/f'examples/socialjax_private_{args.budget}_seed{seed}_v1/eval/cleanup.json').exists()


def invoke(script, arguments):
    sys.argv = [script]+arguments
    runpy.run_path(str(ROOT/'scripts'/script),run_name='__main__')


completed = []
for seed in plan['seeds']:
    name = f'socialjax_private_{args.budget}_seed{seed}_v1'
    base = ROOT/'examples'/name
    for mode in ['independent','shared']:
        if not (base/f'eval_rng_{mode}/cleanup.json').exists():
            invoke('socialjax_action_rng_control.py',['--run',name,'--mode',mode,'--gpu'])
        if mode == 'independent':
            invoke('verify_socialjax_rng_identity.py',['--run',name])
    invoke('socialjax_rng_control_analysis.py',['--run',name])
    completed.append(name)
    (out/'progress.json').write_text(json.dumps(dict(completed=completed,total=3,
        status='completed' if len(completed)==3 else 'running'),indent=2))
    # Each evaluator is a separate jitted function; free obsolete compilations.
    import jax
    jax.clear_caches()
    gc.collect()
print('ALL_THREE_RNG_CONTROLS_COMPLETED',args.budget,flush=True)
