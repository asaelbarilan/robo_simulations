"""Declared all-checkpoint cleaning-availability control; no training changes."""
from pathlib import Path
import gc
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'docs/socialjax_cleanup_cleaning_ablation_plan.json'


def main():
    plan = json.loads(PLAN.read_text())
    cases = [(b,s,f'socialjax_private_{b}_seed{s}_v1') for b in plan['budgets'] for s in plan['training_seeds']]
    missing = [name for _,_,name in cases if not (ROOT/'examples'/name/'eval/cleanup.json').exists()]
    if missing:
        raise SystemExit('Not ready; missing reference evaluations: '+', '.join(missing))
    audit = json.loads((ROOT/'docs/socialjax_cleanup_reward_discovery_audit.json').read_text())
    evaluator_path = ROOT/'scripts/socialjax_frozen_eval.py'
    assert hashlib.sha256(evaluator_path.read_bytes()).hexdigest() == audit['evaluation_source_sha256']
    sys.argv = ['socialjax_frozen_eval.py','cleanup','--gpu']
    import socialjax_frozen_eval as evaluate
    import numpy as np
    out = ROOT/'examples/socialjax_cleaning_ablation_v1'
    out.mkdir(exist_ok=True)
    completed, rows = [], []
    for budget,seed,name in cases:
        base = ROOT/'examples'/name
        reference = json.loads((base/'eval/cleanup.json').read_text())
        protocol = json.loads((base/'cleanup_protocol.json').read_text())
        cfg = protocol['executed_config']
        assert cfg['TOTAL_TIMESTEPS']==budget and cfg['SEED']==seed and not cfg['PARAMETER_SHARING']
        assert not any(protocol['effective_reward_flags'].values())
        target = base/'eval_no_clean/cleanup.json'
        if not target.exists():
            sys.argv = ['socialjax_frozen_eval.py','cleanup','--gpu','--run',name,'--disable-clean']
            evaluate.main()
        intervention = json.loads(target.read_text())
        assert intervention['intervention'] == 'disable_all_cleaning'
        assert reference['intervention'] == 'none'
        sha = hashlib.sha256((base/'cleanup_params.msgpack').read_bytes()).hexdigest()
        for data in [reference,intervention]:
            assert data['checkpoint_sha256']==sha and data['source_commit']==plan['source_commit']
            assert data['seeds']==plan['evaluation_worlds'] and data['steps_per_episode']==1000
            assert len(data['rows'])==16
        for label in ['initial',f'trained_{budget}']:
            for world in plan['evaluation_worlds']:
                values = {}
                for mode,folder,data in [('normal','eval',reference),('no_clean','eval_no_clean',intervention)]:
                    with np.load(base/folder/f'cleanup_{world}_{label}.npz') as trace:
                        rewards,actions,intended = trace['rewards'],trace['actions'],trace['intended']
                        assert rewards.shape==actions.shape==intended.shape==(1000,7)
                        assert np.isfinite(rewards).all() and np.flatnonzero(trace['dones']).tolist()==[999]
                        expected = np.where(intended==8,6,intended) if mode=='no_clean' else intended
                        assert np.array_equal(actions,expected)
                        record = next(r for r in data['rows'] if r['seed']==world and r['policy']==label)
                        returns = rewards.sum(0)
                        assert np.array_equal(returns,record['returns_by_agent'])
                        assert np.array_equal((actions==8).sum(0),record['clean_actions_by_agent'])
                        assert np.array_equal((intended==8).sum(0),record['requested_clean_actions_by_agent'])
                        values[mode] = returns
                rows.append(dict(seed=seed,budget=budget,policy=label,world=world,
                                 private_returns={k:v.tolist() for k,v in values.items()},
                                 normal_minus_no_clean=(values['normal']-values['no_clean']).tolist()))
        completed.append(dict(seed=seed,budget=budget,directory=name,checkpoint_sha256=sha))
        (out/'progress.json').write_text(json.dumps(dict(completed=completed,total=6,
            status='completed' if len(completed)==6 else 'running'),indent=2))
        evaluate.jax.clear_caches()
        gc.collect()
    assert len(rows)==96
    result = dict(status='All six declared cleaning-availability controls complete',rows=rows,
                  plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                  evaluator_sha256=audit['evaluation_source_sha256'],
                  interpretation=plan['interpretation'],limits=plan['limitations'])
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print('ALL_SIX_CLEANING_ABLATIONS_COMPLETED',flush=True)


if __name__=='__main__':
    main()
