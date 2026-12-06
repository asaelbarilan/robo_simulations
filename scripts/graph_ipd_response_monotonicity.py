"""Exhaustive single-bit history contrasts; exploratory response-rule diagnostic."""
from pathlib import Path
import hashlib
import json
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--round', type=int, choices=[20000, 50000, 100000, 200000], default=100000)
ROUND = parser.parse_args().round

OUT = Path(__file__).resolve().parents[1] / f'examples/graph_ipd_player_probe{ROUND}_v1'
source = OUT / 'result.json'
data = json.loads(source.read_text())
results = {}
for name, group in data['results'].items():
    indices = {tuple(history): index for index, history in enumerate(group['history_bits'])}
    assert len(indices) == 32 and all(len(h) == 5 and set(h) <= {0, 1} for h in indices)
    actors = []
    for actor in group['actors']:
        edges = []
        for history, index in indices.items():
            for bit in range(5):
                if history[bit] == 1:
                    continue
                changed = list(history); changed[bit] = 1
                target = indices[tuple(changed)]
                before, after = actor['greedy_actions'][index], actor['greedy_actions'][target]
                edges.append(dict(from_history_index=index, to_history_index=target, bit=bit,
                    greedy_change=after-before, pC_change=actor['pC_by_history'][target]-actor['pC_by_history'][index]))
        assert len(edges) == 80
        up = sum(e['greedy_change'] > 0 for e in edges)
        down = sum(e['greedy_change'] < 0 for e in edges)
        category = 'constant' if up+down == 0 else 'only_positive' if down == 0 else 'only_negative' if up == 0 else 'mixed'
        assert (category == 'constant') == (actor['category'] != 'history_conditional')
        actors.append(dict(agent=actor['agent'], category=category, upward_edges=up, downward_edges=down,
                           unchanged_edges=80-up-down, edges=edges))
    results[name] = dict(actors=actors, categories={c: sum(a['category'] == c for a in actors)
        for c in ['constant', 'only_positive', 'only_negative', 'mixed']},
        upward_edges=sum(a['upward_edges'] for a in actors), downward_edges=sum(a['downward_edges'] for a in actors),
        unchanged_edges=sum(a['unchanged_edges'] for a in actors))
(OUT / 'response_monotonicity.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    results=results, training_round=ROUND, scope=f'All80 D-to-C single-bit history replacements per player,32 players per population; fixed{ROUND} policies',
    limits=['Exploratory follow-up after inspecting policy categories', 'Finite input-output property, not causal long-run reciprocity or intrinsic motivation',
            'Synthetic legal inputs are not weighted by empirical visitation', 'One training population per condition; input edges are not independent training replicates']), indent=2))
print(json.dumps({k: {n: v[n] for n in ['categories', 'upward_edges', 'downward_edges', 'unchanged_edges']} for k, v in results.items()}))
