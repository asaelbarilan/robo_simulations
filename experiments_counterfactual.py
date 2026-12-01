"""Exploratory participation intervention; no inference of altruistic motivation."""
from pathlib import Path
from dataclasses import asdict
import hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from uavsim.swarm import Config,rollout
from uavsim.policies import LocalRescuer


class Stay:
    def act(self,obs): return dict(velocity=[0,0,0],intent=None)


def main():
    out=ROOT/'outputs/counterfactual'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in [2060,2061,2062]:
        c=Config(seed=seed,agents=6,tasks=12,duration=40,sensor_range=6,
                 communication=True,coalition=2,loss_agent=-1,hazard_rate=.02)
        baseline=rollout(c,LocalRescuer)
        for agent in range(6):
            counter=rollout(c,lambda i:Stay() if i==agent else LocalRescuer(i))
            assert np.array_equal(baseline.hazard_draw,counter.hazard_draw)
            assert np.array_equal(baseline.radio_draw,counter.radio_draw)
            team=baseline.metrics()['rescued']-counter.metrics()['rescued']
            credit=float(baseline.credit[agent]-counter.credit[agent])
            distance=float(baseline.distance[agent]-counter.distance[agent])
            rows.append(dict(seed=seed,agent=agent,config=asdict(c),
                delta_team_rescues=team,delta_agent_credit=credit,delta_agent_distance=distance,
                cost_sensitivity=[dict(cost_per_meter=cost,delta_declared_private_score=credit-cost*distance,
                    costly_team_help_under_this_score=bool(team>0 and credit-cost*distance<0)) for cost in [0.,.01,.1]],
                baseline_team=baseline.metrics(),counterfactual_team=counter.metrics()))
        print(f'counterfactual seed {seed}: six interventions recorded',flush=True)
    result=dict(kind='Policy participation intervention, not learned preference or altruism evidence',
        horizon_seconds=40,interventions=len(rows),simulator_rollouts=21,
        estimand='Full local policy minus stationary velocity/empty-intent policy for exactly one agent; other agents retain their adaptive policies',
        private_score='Evaluator-defined own rescue credit minus cost_per_meter * path length; coefficients illustrative and not fitted. This is not the controller reward or an accepted unique definition of altruism.',
        outcome_scope='Whole common 40-second horizon, including motion after completion. This differs intentionally from mission-end survivor metrics.',
        comparison='Paired initial tasks and exogenous draws, but trajectories, exposure and teammate responses may differ causally',
        limits=['Staying still is one named baseline, not the best selfish alternative',
                'The idle agent remains physically present and can contribute to a nearby coalition; it is not removed',
                'Delta team rescues includes the focal agent; recipient-specific benefit is not isolated',
                'Costs omit physical energy, wear and actual human/operator preferences',
                'Positive team effect plus negative declared score is operational costly participation only, not biological or psychological altruism',
                'Three development seeds; do not generalize prevalence or choose a cost to manufacture altruism'],
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['experiments_counterfactual.py','src/uavsim/swarm.py','src/uavsim/policies.py']},
        rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'interventions':len(rows),'team_positive':sum(r['delta_team_rescues']>0 for r in rows),'team_negative':sum(r['delta_team_rescues']<0 for r in rows),'team_zero':sum(r['delta_team_rescues']==0 for r in rows)}))


if __name__=='__main__': main()
