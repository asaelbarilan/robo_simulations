"""Validate paired single-action intervention; no efficacy claim from this pilot."""
from pathlib import Path
import json
import numpy as np
from graph_ipd_evaluation_metrics import world_metrics
ROOT=Path(__file__).resolve().parents[1]/'examples'
baseline=ROOT/'graph_ipd_eval_plumbing_self_v1'
base_audit=json.loads((baseline/'result.json').read_text())['worlds'][0]
branches={};audits={}
for branch in ['sampled','0','1']:
    src=ROOT/f'graph_ipd_action_plumbing_{branch}_v2'
    audit=json.loads((src/'result.json').read_text());assert len(audit['worlds'])==1
    a=audit['worlds'][0];assert a['policy_unchanged'];audits[branch]=a
    assert [x['policy_sha256'] for x in a['actors']]==[x['policy_sha256'] for x in base_audit['actors']]
    record=json.loads((src/'world10000/action_intervention.json').read_text())
    r=np.array(record['rewards_by_round_and_player']);assert r.shape==(100,32)
    metrics=world_metrics(src/'world10000',100)
    assert np.allclose(r.sum(axis=0),[x['private_return'] for x in metrics['agents']],atol=1e-8,rtol=0)
    branches[branch]=record
assert [a['decision_sha256'] for a in audits['sampled']['actors']]==[a['decision_sha256'] for a in base_audit['actors']]
for file in ['actionpairs.npy','selections.npy']:
    assert np.array_equal(np.load(baseline/'world10000'/file),np.load(ROOT/'graph_ipd_action_plumbing_sampled_v2/world10000'/file))
assert branches['0']['prefix_decision_hashes']==branches['1']['prefix_decision_hashes']==branches['sampled']['prefix_decision_hashes']
a=branches['0']['event'];b=branches['1']['event'];assert a['round']==b['round']==11 and a['agent']==b['agent']==0
assert {k:v for k,v in a.items() if k!='played_action'}=={k:v for k,v in b.items() if k!='played_action'}
d=np.array(branches['0']['rewards_by_round_and_player']);c=np.array(branches['1']['rewards_by_round_and_player'])
assert np.array_equal(c[:10],d[:10]);expected=np.zeros(32);expected[0]=-.1;expected[a['partner']]=.5
assert np.allclose(c[10]-d[10],expected,atol=1e-8,rtol=0)
OUT=ROOT/'graph_ipd_action_plumbing_validation_v1';OUT.mkdir(exist_ok=True)
(OUT/'result.json').write_text(json.dumps(dict(status='passed implementation validation only',identity_replay_exact=True,
    all64_prefix_decision_hashes_identical=True,material_accounts_verified=96,event=a,
    immediate_C_minus_D=(c[10]-d[10]).tolist(),
    interpretation='This validates the instrument, not a finding of learned altruism. The forced actions need not be preferred by the original policy. Full causal-return experiments remain to be prespecified.'),indent=2))
print('PASS: exact identity replay, all64 action/selection prefix hashes, matched intervention state, immediate private cost/recipient benefit,96 material accounts')
