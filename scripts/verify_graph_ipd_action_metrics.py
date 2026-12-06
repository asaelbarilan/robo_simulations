"""Check effect signs/discounting and reject a corrupted paired prefix."""
from pathlib import Path
import json,copy
import numpy as np
from graph_ipd_action_metrics import paired_action_metrics
ROOT=Path(__file__).resolve().parents[1]/'examples'
d=json.loads((ROOT/'graph_ipd_action_plumbing_0_v2/world10000/action_intervention.json').read_text())
c=json.loads((ROOT/'graph_ipd_action_plumbing_1_v2/world10000/action_intervention.json').read_text())
r=paired_action_metrics(d,c,horizons=(1,10,90))
for row in r['effects'][:2]:
    assert abs(row['actor_delta']+.1)<1e-8 and abs(row['recipient_delta']-.5)<1e-8
    assert row['category']=='costly_to_actor_beneficial_to_others_total'
diff=np.array(c['rewards_by_round_and_player'])-np.array(d['rewards_by_round_and_player'])
expected=sum((.99**i)*diff[10+i,d['event']['agent']] for i in range(90))
assert abs(r['effects'][-1]['actor_delta']-expected)<1e-8
for change in ['hash','prefix_reward','immediate_reward']:
    bad=copy.deepcopy(c)
    if change=='hash':bad['prefix_decision_hashes'][0]['act']='corrupted'
    elif change=='prefix_reward':bad['rewards_by_round_and_player'][0][0]+=1
    else:bad['rewards_by_round_and_player'][10][0]+=1
    try:paired_action_metrics(d,bad,horizons=(1,))
    except AssertionError:pass
    else:raise AssertionError('Accepted corrupted pairing: '+change)
print('PASS: immediate costs, discounted accumulation, and three corrupted-pair rejection checks')
