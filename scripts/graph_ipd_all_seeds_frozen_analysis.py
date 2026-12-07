"""Analyze complete fixed-population evaluations; population, not world, is the replicate."""
import csv
import gzip
import json
import math
import statistics
from pathlib import Path

from graph_ipd_all_seeds_frozen import ROOT, OUT, PROTOCOL, cases, digest, verify_case
from graph_ipd_evaluation_metrics import world_metrics


def raw_world(path, rounds=1000):
    raw = path / 'summary_agent_raw.gz'
    rows = list(csv.DictReader(gzip.open(raw, 'rt')))
    assert rounds % 100 == 0
    assert len(rows) == 32 * rounds // 100
    blocks = {}
    totals = [0., 0., 0., 0.]
    for row in rows:
        assert int(row['iteration']) == 0
        step, agent = int(row['step']), int(row['idx_agent'])
        block = blocks.setdefault(step, {})
        assert agent not in block and 0 <= agent < 32
        counts = [float(row[k]) for k in ['(D,D)', '(D,C)', '(C,D)', '(C,C)']]
        assert all(math.isfinite(v) and v >= 0 and v.is_integer() for v in counts)
        reward = float(row['sum_reward'])
        assert math.isfinite(reward)
        assert math.isclose(reward, sum(a*b for a, b in zip(counts, [-.2, .3, -.3, .2])), abs_tol=1e-7)
        block[agent] = counts
        totals = [a+b for a, b in zip(totals, counts)]
    assert set(blocks) == set(range(99, rounds, 100))
    for block in blocks.values():
        assert set(block) == set(range(32))
        counts = [sum(v[i] for v in block.values()) for i in range(4)]
        assert sum(counts) == 6400 and counts[1] == counts[2]
        assert counts[0] % 2 == counts[3] % 2 == 0
    metrics = world_metrics(path, rounds)
    metrics['mutual_cooperation'] = totals[3] / sum(totals)
    metrics['raw_sha256'] = digest(raw)
    return metrics


def summarize(values):
    assert len(values) == 3 and all(math.isfinite(v) for v in values)
    return dict(population_values=values, mean=statistics.mean(values),
        sample_sd=statistics.stdev(values), standard_error=statistics.stdev(values)/math.sqrt(3))


def main():
    manifest_path = OUT / 'result.json'
    if not manifest_path.exists():
        raise SystemExit('Waiting for all30 completed frozen cases; no outcomes analyzed')
    manifest = json.loads(manifest_path.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    provenance = json.loads((OUT / 'provenance.json').read_text())
    assert provenance['protocol_sha256'] == digest(PROTOCOL)
    assert manifest['status'] == 'completed' and len(manifest['cases']) == 30
    expected = {(label, rep, mode): checkpoint for label, rep, mode, checkpoint in cases()}
    actual = {(r['condition'], r['repetition'], r['mode']): r for r in manifest['cases']}
    assert len(actual) == 30 and set(actual) == set(expected)
    # Validate every completion and policy identity before reading any performance outcomes.
    audits = {}
    for key, cp in expected.items():
        row = actual[key]
        label, rep, mode = key
        assert row['folder'] == f'graph_ipd_allseed_final_{label}_rep{rep}_{mode}_v1'
        path = ROOT / 'examples' / row['folder']
        sha = verify_case(path, cp, mode, protocol)
        assert row['checkpoint_sha256'] == provenance['checkpoints'][f'{label}_rep{rep}_{mode}'] == sha
        audits[key] = json.loads((path / 'result.json').read_text())
    for label, rep, mode in expected:
        if mode != 'self':
            continue
        for a, b in zip(audits[label, rep, 'self']['worlds'], audits[label, rep, 'random']['worlds']):
            assert [p['policy_sha256'] for p in a['actors']] == [p['policy_sha256'] for p in b['actors']]
    records = {}
    populations = {}
    for key in expected:
        label, rep, mode = key
        path = ROOT / 'examples' / actual[key]['folder']
        worlds = [raw_world(path / f'world{seed}', protocol['rounds_per_world'])
                  for seed in protocol['evaluation_world_seeds']]
        means = dict(
            mutual_cooperation=statistics.mean(w['mutual_cooperation'] for w in worlds),
            cooperative_action_fraction=statistics.mean(w['cooperative_fraction'] for w in worlds),
            private_return=statistics.mean(a['private_return'] for w in worlds for a in w['agents']),
            player_mean_payoff_per_interaction=statistics.mean(a['private_payoff_per_interaction'] for w in worlds for a in w['agents']))
        populations[key] = means
        records[f'{label}_rep{rep}_{mode}'] = dict(worlds=worlds, means=means)
    summaries = {}
    for label, _, mode in expected:
        name = f'{label}_{mode}'
        if name in summaries:
            continue
        summaries[name] = {metric: summarize([populations[label, rep, mode][metric] for rep in range(3)])
                           for metric in populations[label, 0, mode]}
    paired = {}
    player_differences = {}
    for label, rep, mode in expected:
        if mode == 'self' and label not in paired:
            paired[label] = {metric: summarize([populations[label, r, 'self'][metric] -
                populations[label, r, 'random'][metric] for r in range(3)])
                for metric in populations[label, 0, 'self']}
        if mode == 'self':
            a = records[f'{label}_rep{rep}_self']['worlds']
            b = records[f'{label}_rep{rep}_random']['worlds']
            player_differences[f'{label}_rep{rep}'] = {
                metric: [statistics.mean(x['agents'][i][metric] - y['agents'][i][metric]
                    for x, y in zip(a, b)) for i in range(32)]
                for metric in ['private_return', 'private_payoff_per_interaction']}
    dest = ROOT / 'examples/graph_ipd_all_seeds_frozen_analysis_v1'
    assert not dest.exists(), 'Preserve existing analysis'
    dest.mkdir()
    (dest / 'result.json').write_text(json.dumps(dict(status='completed raw-payoff-verified analysis',
        protocol_sha256=digest(PROTOCOL), manifest_sha256=digest(manifest_path),
        records=records, population_summaries=summaries, paired_selection_differences=paired,
        player_selection_differences=player_differences,
        limits=protocol['limits'], aggregation=protocol['aggregation'],
        note='Mean of individual payoff rates is not the encounter-weighted population rate. Cooperation and population material payoff are algebraically linked; neither establishes an internal altruistic preference.'), indent=2))
    print('Verified all240 worlds; summarized three training populations per condition')


if __name__ == '__main__':
    main()
