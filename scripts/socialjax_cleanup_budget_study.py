"""Fixed-budget CleanUp study using pinned author IPPO and private rewards.

Fresh training at each budget; not optimizer-resume or full paper reproduction.
"""
from pathlib import Path
import sys, json, hashlib, gc
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/socialjax_cleanup_budget_study_v1'
PLAN = dict(
    task='cleanup', seeds=[30, 31, 32], budgets=[800000, 8000000],
    evaluation_seeds=list(range(27001, 27009)),
    source_commit='ac976f2911a2831760b53ac89a5c4229b1c6e12d',
    reward='Own material reward only; all social reward flags false',
    selection='Every declared seed, final fixed-budget checkpoint; no performance selection',
    reuse='Existing seed30 800k run; all other conditions fresh training',
    primary='Per-agent undiscounted evaluation returns; cleaning counts alone do not establish useful helping',
    limitations=[
        'Author learning-rate annealing horizon changes with total steps: budget plus schedule comparison, not duration alone',
        '8 environments, 16 minibatches, 7 independent networks; smaller batch and budget than paper',
        'Same eight development evaluation worlds, not a protected test set',
        'Three training seeds; evaluation worlds are not independent training replications',
        'No intrinsic altruistic preference inferred from private-reward cooperation',
        'Pinned source retains known agent-overlap issue',
    ],
)


def main():
    OUT.mkdir(exist_ok=True)
    planpath = OUT / 'plan.json'
    if planpath.exists():
        assert json.loads(planpath.read_text()) == PLAN
    else:
        planpath.write_text(json.dumps(PLAN, indent=2), encoding='utf-8')
    if '--plan-only' in sys.argv:
        print(planpath)
        return
    sys.argv = ['socialjax_official_smoke.py', '--gpu-train', '--gpu',
                '--independent', '--task', 'cleanup']
    import socialjax_official_smoke as train
    import socialjax_frozen_eval as evaluate
    manifest = []
    for budget in PLAN['budgets']:
        for seed in PLAN['seeds']:
            name = f'socialjax_private_{budget}_seed{seed}_v1'
            directory = ROOT / 'examples' / name
            sys.argv = ['socialjax_official_smoke.py', '--gpu-train',
                        '--independent', '--task', 'cleanup']
            train.SEED = seed
            train.TRAIN_STEPS = budget
            train.GAMMA_OVERRIDE = None
            train.OUT = directory
            if not (directory / 'cleanup_result.json').exists():
                train.main()
            protocol = json.loads((directory / 'cleanup_protocol.json').read_text())
            cfg = protocol['executed_config']
            result = json.loads((directory / 'cleanup_result.json').read_text())
            assert protocol['source_commit'] == PLAN['source_commit']
            assert cfg['SEED'] == seed and cfg['TOTAL_TIMESTEPS'] == budget
            assert cfg['GAMMA'] == .99 and not cfg['PARAMETER_SHARING']
            assert cfg['NUM_ENVS'] == 8 and cfg['NUM_MINIBATCHES'] == 16
            assert not any(protocol['effective_reward_flags'].values())
            assert result['parameters_finite']
            assert result['optimizer_steps'] == [budget // 8000 * 32] * 7
            if not (directory / 'eval/cleanup.json').exists():
                sys.argv = ['socialjax_frozen_eval.py', 'cleanup', '--gpu', '--run', name]
                evaluate.main()
            manifest.append(dict(seed=seed, budget=budget, directory=name,
                                 checkpoint_sha256=hashlib.sha256(
                                     (directory / 'cleanup_params.msgpack').read_bytes()).hexdigest()))
            progress = dict(completed=manifest, total_runs=6,
                            status='completed' if len(manifest) == 6 else 'running',
                            updated_utc=datetime.now(timezone.utc).isoformat())
            (OUT / 'progress.json').write_text(json.dumps(progress, indent=2))
            train.jax.clear_caches()
            gc.collect()
    print('CLEANUP_BUDGET_STUDY_COMPLETED', flush=True)


if __name__ == '__main__':
    main()
