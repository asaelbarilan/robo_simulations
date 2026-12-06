"""Post-hoc accounting, not causal mediation, of frozen partner transfer returns."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'examples/graph_ipd_cross_population20k_analysis_v1/result.json'
OUT = ROOT/'examples/graph_ipd_cross_return_decomposition_v1'


def components(before, after):
    n0, n1 = before['interactions'], after['interactions']
    c0, c1 = before['cooperative_fraction'], after['cooperative_fraction']
    b0 = before['benefit_received_accounting'] / (.5*n0)
    b1 = after['benefit_received_accounting'] / (.5*n1)
    p0, p1 = before['private_payoff_per_interaction'], after['private_payoff_per_interaction']
    for p, c, b in [(p0,c0,b0),(p1,c1,b1)]:
        assert math.isclose(p, -.2-.1*c+.5*b, abs_tol=1e-9)
    result = dict(interaction_count=(n1-n0)*(p1+p0)/2,
                  own_cooperation_cost=-(n1+n0)/2*.1*(c1-c0),
                  received_cooperation_benefit=(n1+n0)/2*.5*(b1-b0))
    delta = after['private_return']-before['private_return']
    assert math.isclose(sum(result.values()), delta, abs_tol=1e-8)
    return dict(**result, private_return_delta=delta,
                interactions_delta=n1-n0, payoff_rate_delta=p1-p0)


def main():
    data = json.loads(SOURCE.read_text())
    results = {}
    total = 0
    for condition, entry in data['conditions'].items():
        results[condition] = {}
        for name, mix in entry['mixtures'].items():
            rows = []
            for world, effects in zip(mix['worlds'], mix['effects']):
                assert world['seed'] == effects['seed']
                for actual, reference in zip(world['metrics']['agents'], effects['players']):
                    assert actual['agent'] == reference['agent']
                    parts = components(reference['own_origin_baseline'], actual)
                    rows.append(dict(seed=world['seed'], agent=actual['agent'], origin=reference['origin'], **parts))
            assert len(rows) == 8*32
            total += len(rows)
            fields = list(parts)
            players = [dict(agent=i, **{key:float(np.mean([r[key] for r in rows if r['agent']==i])) for key in fields}) for i in range(32)]
            results[condition][name] = dict(rows=rows, players=players,
                means={key:float(np.mean([r[key] for r in rows])) for key in fields},
                players_positive_payoff_rate=sum(r['payoff_rate_delta']>1e-8 for r in players),
                players_negative_payoff_rate=sum(r['payoff_rate_delta']< -1e-8 for r in players))
    assert total == 1024 and not OUT.exists()
    OUT.mkdir()
    result = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        formula='Delta R = Delta n * mean(p) + mean(n) * (-0.1 Delta own_C + 0.5 Delta partner_C)',
        interpretation='Exact symmetric product decomposition per paired world and player, averaged only afterward. Post-hoc descriptive accounting, not independent interventions or causal mediation.',
        limits=['Two early20k populations per code condition; frozen policies',
                'Increased encounters may lose money when mean payoff is negative',
                'Receiving more cooperation need not imply reciprocal altruism',
                'A positive own-cost contribution means cooperating less, not more',
                'All contacts include initiated and received invitations; not physical flight slots'],
        results=results)
    (OUT/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({c:{k:dict(**v['means'],positive_rate=v['players_positive_payoff_rate'],negative_rate=v['players_negative_payoff_rate']) for k,v in d.items()} for c,d in results.items()}))


if __name__ == '__main__':
    main()
