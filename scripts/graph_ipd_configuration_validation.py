"""Validate author-config wrapper before permitting history-length long runs."""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np
import torch
from graph_ipd_evaluation_metrics import world_metrics

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/'examples'
OUT = EX/'graph_ipd_configuration_validation_v1'
rows = []
for length, rounds, folder in [(1,100,'graph_ipd_config_len1_smoke_v1'),
                               (10,100,'graph_ipd_config_len10_smoke_v1'),
                               (5,1000,'graph_ipd_config_len5_regression_v1')]:
    path = EX/folder
    result = json.loads((path/'result.json').read_text())
    progress = json.loads((path/'progress.json').read_text())
    assert progress['status']=='completed' and progress['rounds_per_repetition']==rounds
    config = json.loads((path/'effective_config.json').read_text())
    provenance = json.loads((path/'provenance.json').read_text())
    assert config['state']['len_history']==length and config['state']['agent_id']=='none'
    assert provenance['source_config']==f'configs/paper/ps_len{length}_noid.yaml'
    assert provenance['state_dimension']==2*length
    assert not provenance['fix_loss'] and not provenance['fix_order']
    assert config['matgame']['scores']==[[-.2,.3,-.3,.2],[-.2,-.3,.3,.2]]
    assert len(result['actors'])==64 and sum(sum(a['action_counts']) for a in result['actors'])==64*rounds
    metrics = world_metrics(path, rounds)
    assert metrics['total_interactions']==64*rounds
    checkpoint = path/f'policy_rep0_round{rounds}.pt'
    saved = torch.load(checkpoint, map_location='cpu')
    assert saved['round']==rounds and saved['repetition']==0 and len(saved['actors'])==64
    assert all(torch.isfinite(t).all() for a in saved['actors'] for t in a['parameters'].values())
    rows.append(dict(history_length=length, rounds=rounds, source=folder,
                     checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                     result_sha256=hashlib.sha256((path/'result.json').read_bytes()).hexdigest()))

baseline = EX/'graph_ipd_original_loop_paper_pilot_v1'
regression = EX/'graph_ipd_config_len5_regression_v1'
a=json.loads((baseline/'result.json').read_text())
b=json.loads((regression/'result.json').read_text())
assert len(a['actors'])==len(b['actors'])==64
fields=['name','calls','changed_parameters']
for old,new in zip(a['actors'],b['actors']):
    for field in fields:
        assert old[field]==new[field], (field,old['name'])
for name in ['actionpairs.npy','selections.npy','iterations.npy']:
    assert np.array_equal(np.load(baseline/name),np.load(regression/name)),name
for name in ['summary_agent_raw.gz','summary_selector_raw.gz']:
    assert gzip.decompress((baseline/name).read_bytes())==gzip.decompress((regression/name).read_bytes()),name
traced_baseline = EX/'graph_ipd_long_harness_check_v1'
traced = json.loads((traced_baseline/'result.json').read_text())
assert len(traced['actors'])==64
for old,new in zip(traced['actors'],b['actors']):
    for field in ['name','calls','initial_parameters_sha256','trace_sha256','action_counts','changed_parameters']:
        assert old[field]==new[field], (field,old['name'])
assert not OUT.exists()
OUT.mkdir()
(OUT/'result.json').write_text(json.dumps(dict(status='All pre-long-run validation gates passed',
    runs=rows,regression='Raw summary CSV bytes/outcome arrays and all64 actor names/calls/changed-parameter lists match original1000-round pilot; initial hashes, full call/trace hashes and action counts also match the prior1000-round long-harness check',
    validation_note='First validator invocation failed on missing initial_parameters_sha256 in legacy pilot schema. No experiment mismatch: stronger trace comparison uses existing graph_ipd_long_harness_check_v1; original pilot raw comparison retained.',
    limitation='Plumbing validation only. No performance conclusion or paper-scale replication.'),indent=2))
print('All configuration gates passed; length5 exactly reproduces previous1000-round pilot')
