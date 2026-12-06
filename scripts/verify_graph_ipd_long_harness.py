from pathlib import Path
import json,csv,gzip,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/graph_ipd_long_harness_check_v1';BASE=ROOT/'examples/graph_ipd_original_loop_paper_pilot_replay_v1'
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(gzip.open(p/'summary_agent_raw.gz','rt')))
a=read(OUT/'result.json');b=read(BASE/'result.json')
assert rows(OUT)==rows(BASE)
for name in ['actionpairs.npy','selections.npy','networks/nets.npy']:
    assert np.array_equal(np.load(OUT/name),np.load(BASE/name))
for x,y in zip(a['actors'],b['actors']):
    assert x['initial_parameters_sha256']==y['initial_parameters_sha256']
    for kind,trace in y['trace'].items():
        expected=hashlib.sha256(b''.join(int(v).to_bytes(4,'little',signed=True) for v in trace)).hexdigest()
        assert x['trace_sha256'][kind]==expected
        assert x['trace'][kind]==trace[:100]
weights=torch.load(OUT/'policy_rep0_round1000.pt',map_location='cpu',weights_only=True)
assert len(weights['actors'])==64 and weights['round']==1000
assert all(torch.isfinite(v).all() for actor in weights['actors'] for v in actor['parameters'].values())
progress=[json.loads(line) for line in (OUT/'progress_history.jsonl').read_text().splitlines()]
assert [p['completed_rounds'] for p in progress]==list(range(100,1001,100))
for p in progress:
    block=[r for r in rows(BASE) if int(r['step'])+1==p['completed_rounds']]
    c=sum(float(r['(C,D)'])+float(r['(C,C)']) for r in block)/6400
    assert p['cooperation_last_block']==c
result={'status':'passed','checks':['All original recorded outcomes reproduced','All streamed decision hashes identical to full-trace baseline','First100 decision prefixes identical','All ten progress blocks match original summaries','64 finite policy parameter sets load successfully'],'snapshot_sha256':hashlib.sha256((OUT/'policy_rep0_round1000.pt').read_bytes()).hexdigest()}
(OUT/'harness_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
