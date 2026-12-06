"""Predeclared paired gamma control; original IPPO, no social reward."""
from pathlib import Path
import sys,json,hashlib,gc
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/socialjax_horizon_study_v1'
OUT.mkdir(exist_ok=True)
plan=dict(task='harvest_open',training_seeds=[30,31,32],gammas=[.99,.999],
    steps_per_run=800000,evaluation_seeds=list(range(27001,27009)),
    reward='Unmodified own material rewards; all social flags disabled',
    selection='Final policy at fixed budget; no best-checkpoint or best-seed selection',
    primary=['undiscounted personal returns','undiscounted team return as descriptive sum',
             'resource extinction frequency and time'],
    secondary='Score EVERY policy using both gamma=.99 and gamma=.999 for a common comparison',
    reuse='Seed30 gamma=.99 completed before this study; all other runs newly trained. Evaluation seeds are development seeds already used, not a protected held-out test.',
    controls='Matched initialization seeds, env batch, rollout length, optimizer, budget, GAE lambda, local observations; only gamma differs within pairs',
    limits=['Three training seeds are exploratory','Shorter budget and smaller batch than paper',
            'Gamma changes return/advantage estimation, not memory or social preference',
            'Resource restraint alone is not evidence of altruistic preferences',
            'GAE lambda remains .95; a larger gamma does not guarantee adequate long-range credit assignment',
            'Pinned author release contains reported agent-overlap issue'])
planpath=OUT/'plan.json'
if planpath.exists():assert json.loads(planpath.read_text())==plan
else:planpath.write_text(json.dumps(plan,indent=2))
sys.argv=['socialjax_official_smoke.py','--gpu-train','--gpu','--independent','--task','harvest_open']
import socialjax_official_smoke as train
import socialjax_frozen_eval as evaluate

def run_name(seed,gamma):
    suffix='' if gamma==.99 else f'_gamma{str(gamma).replace(".","p")}'
    return f'socialjax_private_800000_seed{seed}{suffix}_v1'

manifest=[]
for seed in plan['training_seeds']:
    for gamma in plan['gammas']:
        name=run_name(seed,gamma);directory=ROOT/'examples'/name
        sys.argv=['socialjax_official_smoke.py','--gpu-train','--independent','--task','harvest_open']
        train.SEED=seed;train.GAMMA_OVERRIDE=gamma if gamma!=.99 else None;train.OUT=directory
        if not (directory/'harvest_open_result.json').exists():
            print(f'TRAIN seed={seed} gamma={gamma}',flush=True)
            train.main()
        protocol=json.loads((directory/'harvest_open_protocol.json').read_text())
        cfg=protocol['executed_config'];result=json.loads((directory/'harvest_open_result.json').read_text())
        assert cfg['SEED']==seed and cfg['GAMMA']==gamma and cfg['TOTAL_TIMESTEPS']==800000
        assert not cfg['PARAMETER_SHARING'] and not any(protocol['effective_reward_flags'].values())
        assert result['optimizer_steps']==[3200]*7
        if not (directory/'eval/harvest_open.json').exists():
            print(f'EVAL seed={seed} gamma={gamma}',flush=True)
            sys.argv=['socialjax_frozen_eval.py','harvest_open','--gpu','--run',name]
            evaluate.main()
        manifest.append(dict(seed=seed,gamma=gamma,directory=name,status='completed',
            checkpoint_sha256=hashlib.sha256((directory/'harvest_open_params.msgpack').read_bytes()).hexdigest()))
        (OUT/'progress.json').write_text(json.dumps(dict(completed=manifest,total_runs=6,
            updated_utc=datetime.now(timezone.utc).isoformat()),indent=2))
        train.jax.clear_caches();gc.collect()
print('HORIZON_STUDY_COMPLETED',flush=True)
