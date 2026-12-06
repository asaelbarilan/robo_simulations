"""Validate every branch against its reference; summarize only a complete study."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from graph_ipd_action_metrics import paired_action_metrics
from graph_ipd_evaluation_metrics import world_metrics

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT/'examples'
PLAN = json.loads((ROOT/'docs/graph_ipd_repeated_future_protocol.json').read_text())


def validate_branch(condition, case):
    path = EX/case['output']
    audit = json.loads((path/'result.json').read_text())
    protocol = json.loads((path/'protocol.json').read_text())
    checkpoint = EX/f'graph_ipd_long_{condition}_v1/policy_rep0_round20000.pt'
    assert protocol['checkpoint_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert not protocol['learning'] and protocol['mode']=='self' and protocol['steps']==1100
    assert protocol['seeds']==[case['world']]
    intervention = dict(agent=case['agent'],round=101,action=str(case['action']),original_sampling_rng_retained=True)
    assert protocol['single_action_intervention'] == intervention
    expected_seed = 20000 + (case['agent']*4+case['world']-10000)*8 + case['future']
    assert case['fork_seed']==expected_seed==protocol['future_control']['future_seed']
    assert len(audit['worlds'])==1 and audit['worlds'][0]['seed']==case['world']
    assert audit['worlds'][0]['policy_unchanged']
    world = path/f'world{case["world"]}'
    record = json.loads((world/'action_intervention.json').read_text())
    reference_path = EX/f'graph_ipd_action20k_{condition}_a{case["agent"]}_{case["action"]}_v1'
    reference = json.loads((reference_path/f'world{case["world"]}/action_intervention.json').read_text())
    reference_audit = json.loads((reference_path/'result.json').read_text())
    ref_world = next(w for w in reference_audit['worlds'] if w['seed']==case['world'])
    assert [a['policy_sha256'] for a in audit['worlds'][0]['actors']]==[a['policy_sha256'] for a in ref_world['actors']]
    assert record['event']==reference['event'] and record['prefix_decision_hashes']==reference['prefix_decision_hashes']
    rewards = np.asarray(record['rewards_by_round_and_player'])
    assert rewards.shape==(1100,32) and np.isfinite(rewards).all()
    assert np.array_equal(rewards[:101],np.asarray(reference['rewards_by_round_and_player'])[:101])
    fork = record['future_control']
    assert fork['future_seed']==expected_seed and fork['before_round']==102 and len(fork['actor_rng_hashes'])==64
    metrics = world_metrics(world,1100)
    assert np.allclose(rewards.sum(0),[a['private_return'] for a in metrics['agents']],rtol=0,atol=1e-7)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-ready',action='store_true')
    args=parser.parse_args()
    manifests={}
    for condition in PLAN['conditions']:
        path=EX/f'graph_ipd_repeated_future_{condition}_v1'
        if args.verify_ready:
            manifests[condition]=json.loads((path/'progress.json').read_text())['cases'] if (path/'progress.json').exists() else []
        else:
            assert (path/'result.json').exists(), 'Complete both batches before comparative analysis'
            manifests[condition]=json.loads((path/'result.json').read_text())['cases']
            expected=[(a,w,f,c) for a in PLAN['agent_ids'] for w in PLAN['worlds'] for f in PLAN['future_indices'] for c in PLAN['actions']]
            assert [(r['agent'],r['world'],r['future'],r['action']) for r in manifests[condition]]==expected
    if args.verify_ready:
        for condition,cases in manifests.items():
            for case in cases:validate_branch(condition,case)
        print(json.dumps(dict(status='Completed branch prefixes, hashes and payoffs validated; no partial outcome analysis',
                              counts={k:len(v) for k,v in manifests.items()})))
        return
    results={}
    for condition,cases in manifests.items():
        states=[]
        for agent in PLAN['agent_ids']:
            for world in PLAN['worlds']:
                futures=[]; original_fork_prefix={}
                for future in PLAN['future_indices']:
                    pair={a:validate_branch(condition,next(c for c in cases if (c['agent'],c['world'],c['future'],c['action'])==(agent,world,future,a))) for a in [0,1]}
                    assert pair[0]['future_control']['actor_rng_hashes']==pair[1]['future_control']['actor_rng_hashes']
                    for action,r in pair.items():
                        prefix=r['future_control']['decision_hashes_through_intervention']
                        if action in original_fork_prefix:assert prefix==original_fork_prefix[action]
                        else:original_fork_prefix[action]=prefix
                    effect=paired_action_metrics(pair[0],pair[1],PLAN['horizons'],PLAN['discounts'])
                    futures.append(dict(future=future,**effect))
                assert len({f['policy_selected_help'] for f in futures})==1
                summaries=[]
                for horizon in PLAN['horizons']:
                    for gamma in PLAN['discounts']:
                        effects=[next(e for e in f['effects'] if e['horizon']==horizon and e['gamma']==gamma) for f in futures]
                        stats={}
                        for key in ['actor_delta','recipient_delta','others_total_delta']:
                            vals=np.asarray([e[key] for e in effects]);sd=float(vals.std(ddof=1))
                            stats[key]=dict(values=vals.tolist(),mean=float(vals.mean()),sample_sd=sd,monte_carlo_se=sd/np.sqrt(8))
                        summaries.append(dict(horizon=horizon,gamma=gamma,statistics=stats))
                states.append(dict(agent=agent,world=world,policy_selected_help=futures[0]['policy_selected_help'],futures=futures,summaries=summaries))
        results[condition]=states
    out=EX/'graph_ipd_repeated_future_analysis_v1';out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(dict(status='Complete fixed repeated-future study',conditions=results,
        limits=PLAN['limits'],interpretation='Conditional sampled effects, not intrinsic preferences, continued partner learning or cross-seed convergence'),indent=2))
    print('All1024 branches validated and64 states summarized')


if __name__=='__main__':main()
