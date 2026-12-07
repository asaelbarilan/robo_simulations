"""Summarize all declared training seeds only after all six batches finish.

No trainer import, checkpoint selection, or partial-result comparison.
The unit of replication is a trained population, not an encounter or player.
"""
import json
import math
import statistics
from pathlib import Path

from graph_ipd_paper_metric_audit import audit

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {
    'history1_original': 'graph_ipd_history1_long_original_v1',
    'history5_original': 'graph_ipd_long_original_v1',
    'history10_original': 'graph_ipd_history10_long_original_v1',
    'history5_corrected': 'graph_ipd_long_corrected_v1',
    'random_original': 'graph_ipd_random_long_original_v1',
    'random_corrected': 'graph_ipd_random_long_corrected_v1',
}


def main():
    # Check every completion gate before reading any outcome data.
    pending = []
    for label, folder in CONDITIONS.items():
        source = ROOT / 'examples' / folder
        progress = json.loads((source / 'progress.json').read_text())
        if progress.get('status') != 'completed' or not (source / 'result.json').exists():
            pending.append(label)
            continue
        assert progress['repetitions'] == 3
        assert progress['rounds_per_repetition'] == 200000
        cfg = json.loads((source / 'effective_config.json').read_text())
        assert cfg['repeat_experiment'] == 3 and cfg['num_steps'] == 200000
    if pending:
        raise SystemExit('Waiting for all declared batches; no outcomes analyzed: ' + ', '.join(pending))

    results = {}
    for label, folder in CONDITIONS.items():
        rows = [audit(ROOT / 'examples' / folder / 'summary_agent_raw.gz', rep)
                for rep in range(3)]
        summary = {}
        for metric in ['mutual_cooperation', 'cooperative_action_fraction']:
            values = [row[metric] for row in rows]
            summary[metric] = dict(values=values, mean=statistics.mean(values),
                sample_sd=statistics.stdev(values),
                standard_error=statistics.stdev(values) / math.sqrt(len(values)))
        results[label] = dict(populations=rows, summary=summary)
    out = ROOT / 'examples' / 'graph_ipd_all_seeds_audit_v1'
    assert not out.exists(), 'Preserve existing results'
    out.mkdir()
    (out / 'result.json').write_text(json.dumps(dict(
        paper='https://arxiv.org/html/2608.28977v1',
        metric='Mutual CC encounters in final100 training rounds; three population seeds',
        conditions=results,
        limits=['Three seeds rather than paper20; standard errors are descriptive, not confidence intervals',
                'Original history1/5/10 are the matched history comparison',
                'Corrected code and random matching are separate interventions',
                'No identity conditions or topology sweep; synchronous adapter',
                'Training performance, not frozen evaluation, intrinsic preference or robotic transfer']),
        indent=2), encoding='utf-8')
    print('All18 trained populations verified and summarized')


if __name__ == '__main__':
    main()
