from pathlib import Path
import json,csv,gzip
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'examples'
NAMES=['graph_ipd_eval_plumbing_self_v1','graph_ipd_eval_plumbing_mixed_self_v1','graph_ipd_eval_plumbing_random_v1']
results=[json.loads((ROOT/n/'result.json').read_text()) for n in NAMES]
assert results[1]['plumbing_only']
a,b,c=[v['worlds'][0] for v in results]
assert all(v['policy_unchanged'] and v['seed']==10000 for v in [a,b,c])
assert a['actors']==b['actors'],'Identity replacement altered decisions'
assert all(x['policy_sha256']==y['policy_sha256']==z['policy_sha256'] for x,y,z in zip(a['actors'],b['actors'],c['actors']))
assert any(x['decision_sha256'].get('select_partner')!=z['decision_sha256'].get('select_partner') for x,z in zip(a['actors'],c['actors']))
records=[]
for name in NAMES:
    rows=list(csv.DictReader(gzip.open(ROOT/name/'world10000/summary_agent_raw.gz','rt')))
    assert len(rows)==32
    total=0;coop=0;reward=0
    for row in rows:
        expected=sum(float(row[k])*w for k,w in [('(D,D)',-.2),('(D,C)',.3),('(C,D)',-.3),('(C,C)',.2)])
        assert np.isclose(expected,float(row['sum_reward']))
        total+=sum(float(row[k]) for k in ['(D,D)','(D,C)','(C,D)','(C,C)'])
        coop+=float(row['(C,D)'])+float(row['(C,C)']);reward+=float(row['sum_reward'])
    assert total==6400
    assert np.isclose(reward/total,-.2+.4*coop/total)
    records.append(dict(name=name,cooperation=coop/total,payoff_per_action=reward/total))
for fname in ['actionpairs.npy','selections.npy','networks/nets.npy']:
    assert np.array_equal(np.load(ROOT/NAMES[0]/'world10000'/fname),np.load(ROOT/NAMES[1]/'world10000'/fname))
out=ROOT/'graph_ipd_eval_plumbing_validation_v1';out.mkdir(exist_ok=True)
d=dict(status='passed',scope='100 rounds, one fresh seed, 1000-round checkpoint; plumbing only, no cross-seed transfer claim',checks=['All loaded policies unchanged','Identity replacement preserves all decision hashes and recorded arrays','Random matching retains exact policy hashes while changing partner choices','Every private payoff row verified','Population mean payoff/cooperation linear identity verified'],records=records)
(out/'result.json').write_text(json.dumps(d,indent=2));print(json.dumps(d))
