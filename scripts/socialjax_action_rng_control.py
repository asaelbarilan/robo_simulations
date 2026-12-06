"""Isolated evaluator instrumentation; leaves active evaluator/trainer unchanged.

Independent mode must reproduce existing GPU traces before shared-key results
are interpreted. Seven key splits are consumed in both modes.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--mode', choices=['independent', 'shared'], required=True)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    assert Path(args.run).name == args.run and args.run.startswith('socialjax_private_')
    base = ROOT / 'examples' / args.run
    reference = base / 'eval/cleanup.json'
    assert reference.exists(), 'Complete reference evaluation required'
    if args.mode == 'shared':
        identity = base / 'eval_rng_independent'
        proof = json.loads((identity / 'identity_verification.json').read_text())
        assert proof['status'] == 'passed' and proof['identical_episode_traces'] == 16
        assert proof['reference_result_sha256'] == hashlib.sha256(reference.read_bytes()).hexdigest()
        assert proof['instrumented_result_sha256'] == hashlib.sha256((identity / 'cleanup.json').read_bytes()).hexdigest()
    out = base / f'eval_rng_{args.mode}'
    assert not out.exists(), 'Do not overwrite a diagnostic attempt'
    sourcepath = ROOT / 'scripts/socialjax_frozen_eval.py'
    raw = sourcepath.read_bytes()
    audit = json.loads((ROOT / 'docs/socialjax_cleanup_reward_discovery_audit.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == audit['evaluation_source_sha256']
    source = sourcepath.read_text()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, ('Unexpected source drift', old)
        source = source.replace(old, new)

    replace("outdir=base/('eval_ecology' if ecology else ('eval_no_clean' if no_clean else 'eval'))",
            f"outdir=base/'eval_rng_{args.mode}'")
    if args.mode == 'shared':
        replace('                    actions.append(pi.sample(seed=action_key).squeeze())',
                '                    if i == 0: shared_action_key = action_key\n'
                '                    actions.append(pi.sample(seed=shared_action_key).squeeze())')
    replace("done['__all__'],intended,apples)",
            "done['__all__'],intended,apples,step_key)")
    replace('rewards,actions,dones,intended,apples=map(',
            'rewards,actions,dones,intended,apples,environment_keys=map(')
    replace("extra={'apples_before_step':apples} if observe_stock else {}",
            "extra={'environment_keys':environment_keys}\n"
            "            if observe_stock: extra['apples_before_step']=apples")
    description = ('Independent per-agent sampling; instrumented identity control'
                   if args.mode == 'independent' else
                   'Shared first-agent sampling key; all seven splits retained; environment RNG stream unchanged')
    replace("intervention='disable_all_cleaning' if no_clean else 'none',", f'intervention={description!r},')
    replace("rng='One batched action key as in author shared-policy evaluation' if official else 'Separate sequential per-agent action keys, matching author evaluation; training uses shared keys',",
            f'rng={description!r},')
    replace("intervention='Replace every requested cleaning action 8 with stay 6; frozen policies' if no_clean else 'none',",
            f'intervention={description!r},')
    out.mkdir()
    (out / 'instrumentation.json').write_text(json.dumps(dict(
        mode=args.mode, source_sha256=hashlib.sha256(raw).hexdigest(),
        transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        reward='Unchanged private reward; frozen models',
        caution='Shared randomness control, not explicit communication or intrinsic altruistic motivation',
    ), indent=2))
    (out / 'instrumented_evaluator.py.txt').write_text(source, encoding='utf-8')
    sys.argv = ['socialjax_frozen_eval.py', 'cleanup', '--run', args.run]
    if args.gpu:
        sys.argv.append('--gpu')
    namespace = dict(__name__='socialjax_rng_instrumented', __file__=str(sourcepath))
    exec(compile(source, str(sourcepath), 'exec'), namespace)
    namespace['main']()
    print('RNG_CONTROL_EVALUATION_COMPLETED', args.mode, args.run, flush=True)


if __name__ == '__main__':
    main()
