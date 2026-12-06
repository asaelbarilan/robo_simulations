"""Material payoff accounting per player; these are costs, not inferred motives."""
from pathlib import Path
import csv,gzip,json,math

def world_metrics(path,rounds,players=32):
    rows=list(csv.DictReader(gzip.open(Path(path)/'summary_agent_raw.gz','rt')))
    totals={i:dict(dd=0.,dc=0.,cd=0.,cc=0.,reward=0.) for i in range(players)}
    for r in rows:
        i=int(r['idx_agent']);assert i in totals
        x=totals[i]
        for k,column in [('dd','(D,D)'),('dc','(D,C)'),('cd','(C,D)'),('cc','(C,C)')]:x[k]+=float(r[column])
        x['reward']+=float(r['sum_reward'])
    agents=[]
    for i,x in totals.items():
        encounters=x['dd']+x['dc']+x['cd']+x['cc'];cooperative=x['cd']+x['cc']
        assert encounters>=rounds
        cost=.1*cooperative;received=.5*(x['dc']+x['cc']);base=-.2*encounters
        assert math.isclose(x['reward'],base-cost+received,abs_tol=1e-7)
        agents.append(dict(agent=i,interactions=encounters,cooperative_actions=cooperative,cooperative_fraction=cooperative/encounters,private_return=x['reward'],private_payoff_per_interaction=x['reward']/encounters,immediate_help_cost_accounting=cost,benefit_delivered_accounting=.5*cooperative,benefit_received_accounting=received,baseline_payoff_accounting=base))
    encounters=sum(a['interactions'] for a in agents);assert encounters==2*players*rounds
    coop=sum(a['cooperative_actions'] for a in agents)/encounters;payoff=sum(a['private_return'] for a in agents)/encounters
    assert math.isclose(payoff,-.2+.4*coop,abs_tol=1e-7)
    return dict(agents=agents,cooperative_fraction=coop,mean_private_payoff_per_interaction=payoff,total_interactions=encounters,interpretation='Accounting decomposes observed material rewards. It does not identify long-run causal sacrifice or internal social preferences.')

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'examples'
    out=root/'graph_ipd_eval_plumbing_validation_v1/per_agent_accounting.json'
    result={mode:world_metrics(root/f'graph_ipd_eval_plumbing_{mode}_v1/world10000',100) for mode in ['self','mixed_self','random']}
    assert result['self']==result['mixed_self']
    out.write_text(json.dumps(result,indent=2));print('Validated private material accounting for96 player-condition records')
