"""Verify the random-training adapter against matched source initialization."""
from pathlib import Path
import json
from graph_ipd_evaluation_metrics import world_metrics
ROOT=Path(__file__).resolve().parents[1]/'examples'
rows={}
for condition,reference in [('original','graph_ipd_long_harness_check_v1'),('corrected','graph_ipd_correction_both_v1')]:
    src=ROOT/f'graph_ipd_random_training_{condition}_pilot_v1'
    result=json.loads((src/'result.json').read_text())
    baseline=json.loads((ROOT/reference/'result.json').read_text())
    provenance=json.loads((src/'provenance.json').read_text())
    assert result['status']=='Completed uniform-random-partner training control'
    assert result['random_matching_calls']==[1000]*32
    assert provenance['matching_during_training']=='uniform_random'
    assert len(result['actors'])==len(baseline['actors'])==64
    for idx,(a,b) in enumerate(zip(result['actors'],baseline['actors'])):
        assert a['name']==b['name'] and a['initial_parameters_sha256']==b['initial_parameters_sha256']
        assert a['changed_parameters'],'Training must update the player and retained selector networks'
        if idx%2:
            selected=a['trace']['select_partner'];assert len(selected)==1000
            assert all(0<=j<32 and j!=idx//2 for j in selected)
    metrics=world_metrics(src,1000)
    assert all(a['interactions']>=1000 for a in metrics['agents'])
    rows[condition]=dict(status='passed',initial_hashes_matched=64,uniform_selector_decisions=32000,
        all_selected_partners_valid=True,material_accounting=metrics,
        interpretation='Short implementation validation only, not a stable cooperation result')
OUT=ROOT/'graph_ipd_random_training_validation_v1';OUT.mkdir(exist_ok=True)
(OUT/'result.json').write_text(json.dumps(rows,indent=2))
print('PASS: 128 initial hashes,64000 uniform decisions, valid partners, all learner updates,64 private payoff accounts')
