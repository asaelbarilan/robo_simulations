from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
checked=[]
for family in ['socialjax_frozen_eval_v1','socialjax_author_checkpoints_v1','socialjax_author_no_clean_v1']:
    for task in ['cleanup','harvest_open']:
        directory=ROOT/'examples'/family
        path=directory/f'{task}.json'
        if not path.exists():continue
        result=json.loads(path.read_text())
        assert result['seeds']==[17001,17002]
        for row in result['rows']:
            trace=np.load(directory/f'{task}_{row["seed"]}_{row["policy"]}.npz',allow_pickle=False)
            assert trace['rewards'].shape==trace['actions'].shape==(1000,7)
            assert np.array_equal(trace['rewards'].sum(axis=0),row['returns_by_agent'])
            assert np.array_equal(np.flatnonzero(trace['dones']),[999])
            if task=='cleanup':
                assert np.array_equal((trace['actions']==8).sum(axis=0),row['clean_actions_by_agent'])
            if family=='socialjax_author_no_clean_v1':
                assert np.array_equal(trace['actions'],np.where(trace['intended']==8,6,trace['intended']))
                assert not (trace['actions']==8).any()
            checked.append(dict(family=family,task=task,seed=row['seed'],policy=row['policy'],status='passed'))
assert len(checked)==20,len(checked)
inv=json.loads((ROOT/'examples/socialjax_author_checkpoints_v1/inventory.json').read_text())
for row in inv:
    p=ROOT.parent/'research/external/SocialJax_v1_1_0/checkpoints'/row['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
(ROOT/'examples/socialjax_author_checkpoints_v1/verification.json').write_text(json.dumps(checked,indent=2))
print(json.dumps({'verified_episodes':len(checked),'agent_returns':len(checked)*7,'trace_steps':len(checked)*1000,'intervention':'verified elementwise','checkpoint_hashes':'passed'}))
