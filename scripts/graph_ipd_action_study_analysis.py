"""Analyze only the complete declared action study; retain every sampled state."""
from pathlib import Path
import json
import numpy as np
from graph_ipd_action_metrics import paired_action_metrics
from graph_ipd_evaluation_metrics import world_metrics
ROOT=Path(__file__).resolve().parents[1];EX=ROOT/'examples'
protocol=json.loads((ROOT/'docs/graph_ipd_action_study20k_protocol.json').read_text())
results={}
for condition in protocol['conditions']:
    batch=EX/f'graph_ipd_action_study20k_{condition}_v1'
    manifest=json.loads((batch/'result.json').read_text())
    batch_protocol=json.loads((batch/'protocol.json').read_text())
    expected=[(i,a) for i in protocol['agent_ids'] for a in protocol['forced_actions']]
    assert [(r['agent'],r['action']) for r in manifest['cases']]==expected
    cases=[]
    for agent in protocol['agent_ids']:
        paths={a:EX/f'graph_ipd_action20k_{condition}_a{agent}_{a}_v1' for a in [0,1]}
        audits={a:json.loads((path/'result.json').read_text()) for a,path in paths.items()}
        for a,path in paths.items():
            p=json.loads((path/'protocol.json').read_text())
            assert p['steps']==protocol['total_rounds'] and p['seeds']==protocol['evaluation_worlds'] and not p['learning']
            assert p['checkpoint_sha256']==batch_protocol['checkpoint_sha256']
            assert p['single_action_intervention']==dict(agent=agent,round=protocol['intervention_round'],action=str(a),original_sampling_rng_retained=True)
            assert [w['seed'] for w in audits[a]['worlds']]==protocol['evaluation_worlds']
        for index,seed in enumerate(protocol['evaluation_worlds']):
            branches={}
            for action,path in paths.items():
                audit=audits[action]['worlds'][index];assert audit['policy_unchanged'] and len(audit['actors'])==64
                world=path/f'world{seed}';record=json.loads((world/'action_intervention.json').read_text())
                assert record['event']['agent']==agent and record['event']['round']==protocol['intervention_round']
                metrics=world_metrics(world,protocol['total_rounds'])
                reward=np.asarray(record['rewards_by_round_and_player'])
                assert reward.shape==(protocol['total_rounds'],32)
                assert np.allclose(reward.sum(axis=0),[a['private_return'] for a in metrics['agents']],atol=1e-7,rtol=0)
                branches[action]=record
            assert [a['policy_sha256'] for a in audits[0]['worlds'][index]['actors']]==[a['policy_sha256'] for a in audits[1]['worlds'][index]['actors']]
            effects=paired_action_metrics(branches[0],branches[1],protocol['horizons_including_intervention'],protocol['discounts'])
            cases.append(dict(agent=agent,world=seed,**effects))
    assert len(cases)==32
    summaries=[]
    for subset in ['all_forced_contrasts','policy_selected_help']:
        selected=cases if subset=='all_forced_contrasts' else [c for c in cases if c['policy_selected_help']]
        for horizon in protocol['horizons_including_intervention']:
            for gamma in protocol['discounts']:
                rows=[next(e for e in c['effects'] if e['horizon']==horizon and e['gamma']==gamma) for c in selected]
                summaries.append(dict(subset=subset,horizon=horizon,gamma=gamma,state_count=len(rows),
                    categories={category:sum(e['category']==category for e in rows) for category in ['costly_to_actor_beneficial_to_others_total','actor_and_others_total_positive','other_or_neutral']},
                    mean_actor_delta=float(np.mean([e['actor_delta'] for e in rows])) if rows else None))
    results[condition]=dict(cases=cases,summaries=summaries)
OUT=EX/'graph_ipd_action_study20k_analysis_v1';OUT.mkdir(exist_ok=True)
(OUT/'result.json').write_text(json.dumps(dict(status='Complete exploratory mechanism study; all declared states retained',results=results,
    limitations=protocol['limits'],interpretation='Observed finite-continuation effects, not estimates from repeated futures at each fixed state. No intrinsic altruism inference.'),indent=2))
print(json.dumps({c:v['summaries'] for c,v in results.items()}))
