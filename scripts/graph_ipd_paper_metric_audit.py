"""Recover last-100-round mutual cooperation from completed training records.

Read only: never import a trainer or modify its live outputs. Each encounter
appears twice in agent summaries, once per participant; that factor cancels.
"""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit(path, repetition=0):
    raw = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode())))
    rows = [r for r in rows if int(r['iteration']) == repetition]
    keys = [(int(r['step']), int(r['idx_agent'])) for r in rows]
    assert len(keys) == len(set(keys)) == 2000 * 32
    assert set(keys) == {(s, i) for s in range(99, 200000, 100) for i in range(32)}
    blocks = {}
    for r in rows:
        step = int(r['step'])
        counts = [float(r[k]) for k in ['(D,D)', '(D,C)', '(C,D)', '(C,C)']]
        assert all(x >= 0 and x.is_integer() for x in counts)
        dd, dc, cd, cc = counts
        assert abs(float(r['sum_reward']) - (-.2*dd+.3*dc-.3*cd+.2*cc)) < 1e-7
        total = blocks.setdefault(step, [0., 0., 0., 0.])
        for i, value in enumerate(counts):
            total[i] += value
    for counts in blocks.values():
        assert sum(counts) == 6400 and counts[1] == counts[2]
        assert counts[0] % 2 == counts[3] % 2 == 0
    final = blocks[199999]
    fraction = final[3] / sum(final)
    individual = (final[2] + final[3]) / sum(final)
    assert fraction <= individual <= (1 + fraction) / 2
    return dict(source=str(path.relative_to(ROOT)), source_sha256=hashlib.sha256(raw).hexdigest(),
                repetition=repetition, completed_rounds=200000, window_rounds=100,
                participant_counts=dict(zip(['DD','DC','CD','CC'], final)),
                encounters=3200, mutual_cooperation=fraction,
                cooperative_action_fraction=individual,
                distinction='CC encounters / all encounters, versus C actions / all actions')


def main():
    result = {}
    for regime in ['learned', 'random']:
        for condition in ['original', 'corrected']:
            folder = ('graph_ipd_long_' if regime == 'learned' else 'graph_ipd_random_long_') + condition + '_v1'
            result[f'{regime}_{condition}'] = audit(ROOT/'examples'/folder/'summary_agent_raw.gz')
    output = ROOT/'examples/graph_ipd_paper_metric200k_v1'
    assert not output.exists(), 'Do not overwrite an existing audit'
    output.mkdir()
    payload = dict(paper='https://arxiv.org/html/2608.28977v1',
        reference='Section4.2 / Figure6: last100 training rounds,20 independent runs',
        results=result, limitations=['Only repetition0 complete in each regime',
        'No20-run mean or confidence interval yet', 'Only history5/noidentity configuration',
        'Synchronous adapter; corrected code is a separate intervention',
        'Training metric, not frozen evaluation or intrinsic altruism'])
    (output/'result.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({k:{n:v[n] for n in ['mutual_cooperation','cooperative_action_fraction']} for k,v in result.items()}))


if __name__ == '__main__':
    main()
