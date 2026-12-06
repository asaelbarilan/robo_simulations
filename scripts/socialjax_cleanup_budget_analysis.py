"""Audit all declared CleanUp runs before comparing budgets; no partial selection."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/socialjax_cleanup_budget_study_v1'


def analyze():
    plan = json.loads((OUT / 'plan.json').read_text())
    progress = json.loads((OUT / 'progress.json').read_text())
    expected = [(b, s) for b in plan['budgets'] for s in plan['seeds']]
    assert progress['status'] == 'completed', 'Study is incomplete; no comparative report'
    assert [(r['budget'], r['seed']) for r in progress['completed']] == expected
    initial_traces, configs, rows = {}, {}, []
    for run in progress['completed']:
        budget, seed = run['budget'], run['seed']
        base = ROOT / 'examples' / run['directory']
        p = json.loads((base / 'cleanup_protocol.json').read_text())
        cfg = p['executed_config']
        result = json.loads((base / 'cleanup_result.json').read_text())
        evaluation = json.loads((base / 'eval/cleanup.json').read_text())
        assert p['source_commit'] == plan['source_commit'] == evaluation['source_commit']
        assert cfg['SEED'] == seed and cfg['TOTAL_TIMESTEPS'] == budget
        assert cfg['GAMMA'] == .99 and not cfg['PARAMETER_SHARING']
        assert not any(p['effective_reward_flags'].values())
        assert not cfg['ENV_KWARGS']['shared_rewards']
        assert result['parameters_finite'] and result['optimizer_steps'] == [budget // 8000 * 32] * 7
        assert evaluation['seeds'] == plan['evaluation_seeds']
        assert evaluation['intervention'] == 'none' and evaluation['steps_per_episode'] == 1000
        checksum = hashlib.sha256((base / 'cleanup_params.msgpack').read_bytes()).hexdigest()
        assert checksum == run['checkpoint_sha256'] == evaluation['checkpoint_sha256']
        # make_train adds derived counters to its in-memory config only; the
        # saved protocol must match across budgets except TOTAL_TIMESTEPS.
        comparable = {k: v for k, v in cfg.items() if k != 'TOTAL_TIMESTEPS'}
        if seed in configs:
            assert comparable == configs[seed], 'Unexpected paired configuration difference'
        configs[seed] = comparable
        outcomes = {}
        expected_rows = {(world, label) for world in plan['evaluation_seeds']
                         for label in ['initial', f'trained_{budget}']}
        assert len(evaluation['rows']) == len(expected_rows)
        assert {(r['seed'], r['policy']) for r in evaluation['rows']} == expected_rows
        for label in ['initial', f'trained_{budget}']:
            rewards, cleaning = [], []
            for world in plan['evaluation_seeds']:
                with np.load(base / 'eval' / f'cleanup_{world}_{label}.npz') as trace:
                    rr, aa = trace['rewards'], trace['actions']
                    assert rr.shape == aa.shape == (1000, 7)
                    assert np.isfinite(rr).all()
                    assert np.flatnonzero(trace['dones']).tolist() == [999]
                    record = next(r for r in evaluation['rows'] if r['seed'] == world and r['policy'] == label)
                    assert np.allclose(rr.sum(0), record['returns_by_agent'], rtol=0, atol=1e-7)
                    clean_counts = (aa == 8).sum(0)
                    assert np.array_equal(clean_counts, record['clean_actions_by_agent'])
                    if label == 'initial':
                        key = seed, world
                        if key in initial_traces:
                            assert np.array_equal(rr, initial_traces[key][0])
                            assert np.array_equal(aa, initial_traces[key][1])
                        else:
                            initial_traces[key] = rr.copy(), aa.copy()
                    rewards.append(rr.sum(0))
                    cleaning.append(clean_counts)
            outcomes[label] = dict(
                returns_by_world_and_agent=np.asarray(rewards).tolist(),
                mean_return_by_agent=np.mean(rewards, axis=0).tolist(),
                mean_team_return=float(np.sum(rewards, axis=1).mean()),
                mean_clean_attempts_by_agent=np.mean(cleaning, axis=0).tolist(),
            )
        rows.append(dict(seed=seed, budget=budget, outcomes=outcomes))
    contrasts = []
    for seed in plan['seeds']:
        pair = [next(r for r in rows if r['seed'] == seed and r['budget'] == b)
                for b in plan['budgets']]
        values = [np.asarray(r['outcomes'][f'trained_{r["budget"]}']['returns_by_world_and_agent'])
                  for r in pair]
        delta = values[1] - values[0]
        contrasts.append(dict(seed=seed, mean_return_delta_by_agent=delta.mean(0).tolist(),
                              mean_team_return_delta=float(delta.sum(1).mean()),
                              paired_world_agent_deltas=delta.tolist()))
    return dict(status='All six declared runs audited', rows=rows, contrasts=contrasts,
                independent_training_seeds=3,
                limitations=plan['limitations'],
                interpretation='Budget and annealing-schedule effect; cleaning attempts alone are not useful helping or altruistic preference.')


if __name__ == '__main__':
    result = analyze()
    (OUT / 'analysis.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['contrasts'], indent=2))
