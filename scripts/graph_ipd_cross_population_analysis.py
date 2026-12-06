"""Validate frozen policy provenance and compare each player with its own origin."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from graph_ipd_evaluation_metrics import world_metrics

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'examples'
PLAN_PATH = ROOT / 'docs/graph_ipd_cross_population20k_protocol.json'
PLAN = json.loads(PLAN_PATH.read_text())


def read_evaluation(condition, name, primary, donor=None):
    path = EX / name
    protocol = json.loads((path / 'protocol.json').read_text())
    audit = json.loads((path / 'result.json').read_text())
    mode = 'self' if donor is None else 'mixed'
    donor = primary if donor is None else donor
    def digest(rep):
        key = f'examples/graph_ipd_long_{condition}_v1/policy_rep{rep}_round20000.pt'
        current = hashlib.sha256((ROOT / key).read_bytes()).hexdigest()
        assert current == PLAN['checkpoint_sha256'][key]
        return current
    assert protocol['checkpoint_sha256'] == digest(primary)
    assert protocol['donor_sha256'] == digest(donor)
    assert protocol['mode'] == mode and not protocol['learning']
    assert protocol['steps'] == PLAN['rounds'] and protocol['seeds'] == PLAN['worlds']
    assert not audit['plumbing_only']
    assert [w['seed'] for w in audit['worlds']] == PLAN['worlds']
    worlds = []
    for record in audit['worlds']:
        assert record['policy_unchanged'] and len(record['actors']) == 64
        world = path / f'world{record["seed"]}'
        metrics = world_metrics(world, PLAN['rounds'])
        selections = np.load(world / 'selections.npy', allow_pickle=False)
        assert selections.shape == (10, 32, 32, 2)
        assert np.isfinite(selections).all() and (selections >= 0).all()
        assert np.array_equal(selections, selections.astype(np.int64))
        counts = selections.sum(axis=(0, 3))
        assert np.array_equal(np.diag(counts), np.zeros(32))
        assert np.array_equal(counts.sum(axis=1), np.full(32, PLAN['rounds']))
        assert np.array_equal(counts.sum(axis=0) + counts.sum(axis=1),
                              [a['interactions'] for a in metrics['agents']])
        worlds.append(dict(seed=record['seed'], metrics=metrics,
                           policy_hashes=[a['policy_sha256'] for a in record['actors']],
                           selection_counts=counts.tolist()))
    return worlds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--verify-baselines', action='store_true')
    args = p.parse_args()
    if not args.verify_baselines:
        for condition in PLAN['conditions']:
            manifest = json.loads((EX / f'graph_ipd_cross_population20k_{condition}_v1/result.json').read_text())
            assert manifest['status'] == 'completed'
            assert [{k: case[k] for k in declared} for case, declared in
                    zip(manifest['cases'], PLAN['new_cases'])] == PLAN['new_cases']
            assert len(manifest['cases']) == len(PLAN['new_cases'])
    results = {}
    for condition in PLAN['conditions']:
        base0 = read_evaluation(condition, PLAN['existing_self0'].format(condition=condition).split('/')[-1], 0)
        if args.verify_baselines:
            continue
        base1 = read_evaluation(condition, f'graph_ipd_cross20k_{condition}_self1_v1', 1)
        baselines = {0: base0, 1: base1}
        mixes = {}
        for case in PLAN['new_cases'][1:]:
            mixed = read_evaluation(condition, f'graph_ipd_cross20k_{condition}_{case["name"]}_v1',
                                    case['primary'], case['donor'])
            origins = [case['donor']] * 16 + [case['primary']] * 16
            cross_mask = np.asarray(origins)[:, None] != np.asarray(origins)[None, :]
            effects = []
            for wi, world in enumerate(mixed):
                expected = [baselines[origins[i // 2]][wi]['policy_hashes'][i] for i in range(64)]
                assert world['policy_hashes'] == expected, 'Wrong player or selector origin'
                players = []
                for i, origin in enumerate(origins):
                    actual = world['metrics']['agents'][i]
                    reference = baselines[origin][wi]['metrics']['agents'][i]
                    players.append(dict(agent=i, origin=origin, own_origin_baseline=reference,
                        differences={key: actual[key] - reference[key] for key in
                                     ['private_return', 'private_payoff_per_interaction',
                                      'interactions', 'cooperative_fraction']}))
                counts = np.asarray(world['selection_counts'])
                effects.append(dict(seed=world['seed'], players=players,
                    cross_origin_selection_fraction=float(counts[cross_mask].sum() / counts.sum())))
            per_player = []
            for i, origin in enumerate(origins):
                per_player.append(dict(agent=i, origin=origin, mean_differences={
                    key: float(np.mean([w['players'][i]['differences'][key] for w in effects]))
                    for key in effects[0]['players'][i]['differences']}))
            mixes[case['name']] = dict(worlds=mixed, effects=effects, per_player=per_player,
                mean_cooperation=float(np.mean([w['metrics']['cooperative_fraction'] for w in mixed])),
                mean_cross_origin_selection_fraction=float(np.mean([w['cross_origin_selection_fraction'] for w in effects])))
        results[condition] = dict(baselines=baselines, mixtures=mixes)
    if args.verify_baselines:
        print('Verified16 existing baseline worlds: checkpoint provenance, frozen policies, material payoffs and selection accounting')
        return
    out = EX / 'graph_ipd_cross_population20k_analysis_v1'
    assert not out.exists(), 'Do not overwrite completed analysis'
    out.mkdir()
    (out / 'result.json').write_text(json.dumps(dict(conditions=results, limits=PLAN['limits'],
        protocol_sha256=hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
        scope='Two training populations per condition, frozen early20k compatibility; not adaptation'), indent=2))
    print('Validated64 worlds and own-origin policy attribution; complete compatibility analysis saved')


if __name__ == '__main__':
    main()
